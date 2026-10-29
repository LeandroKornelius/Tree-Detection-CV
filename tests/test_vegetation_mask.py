import numpy as np
import pytest

from tree_detection_cv.features.vegetation_mask import compute_vegetation_mask
from tree_detection_cv.types.mask_config import MaskConfig
from tree_detection_cv.features import crown_mask, threshold_calibration  # noqa: F401  (import regression)
from tree_detection_cv.features.vegetation_index import (RGB_INDEX_FUNCTIONS, compute_exg,
                                                         compute_ngrdi, compute_vari,
                                                         compute_vegetation_index)
from tree_detection_cv.types.threshold_methods import ThresholdMethod
from tree_detection_cv.types.vegetation_index import VegetationIndex

def compute_mask(vi, cfg):
    vm = compute_vegetation_mask(vi, cfg)
    return vm.mask, vm.info()


GLOBAL_METHODS = [ThresholdMethod.OTSU, ThresholdMethod.LI, ThresholdMethod.YEN,
                  ThresholdMethod.TRIANGLE, ThresholdMethod.ISODATA, ThresholdMethod.MEAN]


def test_every_rgb_index_is_registered():
    assert set(RGB_INDEX_FUNCTIONS) == {i for i in VegetationIndex if i.is_rgb_only}


def test_rgb_indices_match_hand_computation():
    R, G, B = 51, 128, 26
    px = np.array([[[R, G, B]]], np.uint8)
    assert compute_ngrdi(px)[0, 0] == pytest.approx((G - R) / (G + R))
    assert compute_vari(px)[0, 0] == pytest.approx((G - R) / (G + R - B))
    s = R + G + B
    assert compute_exg(px)[0, 0] == pytest.approx((2 * G - R - B) / s)


def test_rgb_index_of_a_one_pixel_wide_crop():
    """Regression: _split_rgb used np.squeeze, which dropped the spatial axis of 1-px crops."""
    assert compute_ngrdi(np.full((1, 5, 3), 100, np.uint8)).shape == (1, 5)


def test_rgb_indices_are_scale_invariant():
    rng = np.random.default_rng(0)
    u8 = rng.integers(1, 255, (64, 64, 3), dtype=np.uint8)
    f32 = u8.astype(np.float32) / 255
    for idx, f in RGB_INDEX_FUNCTIONS.items():
        same = np.isclose(f(u8), f(f32), atol=1e-5)
        # VARI's stability guard is a hard cut: float rounding can flip pixels sitting on it
        assert same.mean() > (0.995 if idx is VegetationIndex.VARI else 1 - 1e-12), idx


def test_vegetation_scores_higher_than_soil(scene):
    veg, soil = scene.gt > 0, scene.gt == 0
    for idx in VegetationIndex:
        v = compute_vegetation_index(idx, scene.rgb, ndvi=scene.encode_uint8(scene.ndvi),
                                     ndre=scene.encode_uint8(scene.ndre))
        assert np.median(v[veg]) > np.median(v[soil]), idx


def test_paired_raster_must_match_rgb_shape(scene):
    with pytest.raises(ValueError, match="does not match"):
        compute_vegetation_index(VegetationIndex.NDVI, scene.rgb, ndvi=scene.ndvi[:-1])


@pytest.mark.parametrize("method", GLOBAL_METHODS)
def test_global_thresholds_on_raw_ndvi(sample, scene, method):
    mask, info = compute_mask(sample.vegetation_index(VegetationIndex.NDVI), MaskConfig(method=method))
    assert -1 <= info["threshold"] <= 1          # physical units: no percentile stretch
    agreement = (mask == (scene.gt > 0)).mean()
    if method is ThresholdMethod.TRIANGLE:
        # Triangle assumes one dominant peak with a long tail; on a bimodal soil/crown histogram
        # it lands on the soil peak. Recorded as an expected E1 outcome, not a defect.
        assert agreement < 0.9
    else:
        assert agreement > 0.9, f"{method}: {agreement:.3f}"


def test_clip_is_in_index_units(sample):
    _, info = compute_mask(sample.vegetation_index(VegetationIndex.NDVI),
                           MaskConfig(clip=(0.5, 0.55)))
    assert 0.5 <= info["threshold"] <= 0.55


def test_physical_cut_t0_keeps_bare_soil(sample, scene):
    """Documents a limitation of crown_mask's default: T = 0 separates vegetation from water and
    most artificial surfaces, but bare soil typically has NDVI ~0.1-0.2 (> 0), so it is kept.
    The synthetic soil (median NDVI ~0.15) reproduces that."""
    mask, info = compute_mask(sample.vegetation_index(VegetationIndex.NDVI),
                              MaskConfig(kind="crown", crown_window=51))
    assert info["threshold_method"] == "crown"
    assert mask[scene.gt == 0].mean() > 0.9           # soil kept as "vegetation"
    otsu, _ = compute_mask(sample.vegetation_index(VegetationIndex.NDVI), MaskConfig())
    assert otsu[scene.gt == 0].mean() < 0.05           # the per-image cut does separate it


def test_local_threshold_splits_fully_vegetated_window():
    """Hypothesis recorded for E1: inside a 100 % vegetated window a local threshold drops part
    of the vegetation by construction."""
    rng = np.random.default_rng(0)
    ndvi = (0.75 + 0.03 * rng.standard_normal((200, 200))).astype(np.float32)
    mask, info = compute_mask(ndvi, MaskConfig(method=ThresholdMethod.LOCAL, min_object_size=None))
    assert info["threshold"] is None and mask.mean() < 0.8


# ── fixed and dataset-level thresholds ───────────────────────────────────────
from tree_detection_cv.features.vegetation_mask import pooled_threshold  # noqa: E402


def _dense_and_sparse(seed=0):
    rng = np.random.default_rng(seed)
    dense = (0.75 + 0.05 * rng.standard_normal((200, 200))).astype(np.float32)   # canopy only
    sparse = np.where(np.arange(200)[None, :] < 100, 0.15, 0.75).astype(np.float32) * np.ones((200, 1))
    sparse = (sparse + 0.05 * rng.standard_normal((200, 200))).astype(np.float32)
    return dense, sparse


def test_per_image_otsu_splits_a_single_class_image():
    """What the dense-forest crops showed: Otsu always cuts an image in two classes."""
    dense, _ = _dense_and_sparse()
    mask, _ = compute_mask(dense, MaskConfig(min_object_size=None))
    assert 0.3 < mask.mean() < 0.7


def test_pooled_threshold_keeps_the_single_class_image_whole():
    dense, sparse = _dense_and_sparse()
    t = pooled_threshold([dense, sparse])
    assert 0.3 < t < 0.6                                    # between soil (0.15) and canopy (0.75)
    cfg = MaskConfig(kind="fixed", fixed_threshold=t, min_object_size=None, label="pooled Otsu")
    m_dense, info = compute_mask(dense, cfg)
    m_sparse, _ = compute_mask(sparse, cfg)
    assert m_dense.mean() > 0.99 and abs(m_sparse.mean() - 0.5) < 0.02
    assert info["threshold_method"] == "fixed" and info["threshold"] == pytest.approx(t)


def test_pooled_threshold_is_deterministic_and_encoding_agnostic():
    dense, sparse = _dense_and_sparse()
    t1 = pooled_threshold([dense, sparse], sample_size=10_000)
    assert t1 == pooled_threshold([dense, sparse], sample_size=10_000)
    enc = lambda v: np.round((np.clip(v, -1, 1) + 1) / 2 * 255).astype(np.uint8)   # drone uint8
    assert pooled_threshold([enc(dense), enc(sparse)]) == pytest.approx(pooled_threshold([dense, sparse]), abs=0.02)


def test_pooled_threshold_rejects_local_methods():
    with pytest.raises(ValueError):
        pooled_threshold([np.zeros((4, 4), np.float32)], ThresholdMethod.LOCAL)


def test_fixed_kind_requires_its_threshold():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        MaskConfig(kind="fixed")
    with pytest.raises(ValidationError):
        MaskConfig(fixed_threshold=0.3)
