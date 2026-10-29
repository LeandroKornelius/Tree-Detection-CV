import numpy as np
import pytest
from skimage.segmentation import slic

from tree_detection_cv.experiments.cache import StageCache
from tree_detection_cv.experiments.config import MaskConfig, PipelineConfig
from tree_detection_cv.experiments.stages import StagePipeline
from tree_detection_cv.features.vegetation_mask import compute_vegetation_mask
from tree_detection_cv.segmentation.superpixels import (build_slic_input, circular_hsv,
                                                        n_segments_for, run_slic,
                                                        smooth_within_mask, to_unit_rgb)
from tree_detection_cv.types.slic_params import SlicInput, SlicParams
from tree_detection_cv.types.threshold_methods import ThresholdMethod
from tree_detection_cv.types.vegetation_index import VegetationIndex


@pytest.fixture(scope="module")
def mask(sample):
    return compute_vegetation_mask(sample.vegetation_index(VegetationIndex.NDVI), MaskConfig()).mask


@pytest.fixture(scope="module")
def rgb(scene):
    return to_unit_rgb(scene.rgb)


def test_rgb_is_not_stretched():
    u8 = np.full((4, 4, 3), 100, np.uint8)
    u8[0, 0] = (10, 200, 30)
    out = to_unit_rgb(u8)
    np.testing.assert_allclose(out[1, 1], 100 / 255, rtol=1e-6)
    np.testing.assert_allclose(out[0, 0], np.array([10, 200, 30]) / 255, rtol=1e-6)


def test_compensated_compactness_reproduces_skimage_lab(rgb, mask):
    """skimage rescales its input to [0, 1] per image. On an RGB that already spans [0, 1] inside
    the mask that rescale is the identity, so skimage's convert2lab path is the reference. Our
    explicit LAB input, rescaled by skimage with the compensated compactness, must match it."""
    v = rgb[mask]
    rgb01 = np.clip((rgb - v.min()) / (v.max() - v.min()), 0, 1)
    ref = slic(rgb01, n_segments=60, compactness=10, sigma=0, mask=mask, start_label=1, channel_axis=-1)
    p = SlicParams(sigma=0, n_segments=60, target_area=None, compactness=10)
    ours = run_slic(build_slic_input(rgb01, mask, p), mask, p)
    assert (ours.labels == ref).mean() > 0.999
    assert ours.skimage_compactness < 1


def test_without_compensation_skimage_erases_the_input_scale(scene, rgb, mask):
    x = build_slic_input(rgb, mask, SlicParams(input="ndvi"), {"NDVI": scene.ndvi})
    kw = dict(n_segments=40, sigma=0, mask=mask, start_label=1, channel_axis=-1, convert2lab=False)
    assert (slic(x, compactness=10, **kw) == slic(2 * x, compactness=10, **kw)).all()
    p = SlicParams(input="ndvi", sigma=0, n_segments=40, target_area=None)
    assert run_slic(2 * x, mask, p).skimage_compactness == pytest.approx(
        run_slic(x, mask, p).skimage_compactness / 2)


@pytest.mark.parametrize("inp", list(SlicInput))
def test_background_stays_zero_and_vegetation_is_labelled(scene, rgb, mask, inp):
    p = SlicParams(input=inp, target_area=1_500)
    r = run_slic(build_slic_input(rgb, mask, p, {"NDVI": scene.ndvi, "NDRE": scene.ndre}), mask, p)
    assert (r.labels[~mask] == 0).all() and (r.labels[mask] > 0).all()
    assert r.n_effective > 1


@pytest.mark.parametrize("inp", [SlicInput.LAB, SlicInput.HSV_CIRCULAR, SlicInput.NDVI, SlicInput.LAB_NDVI])
def test_inputs_live_on_the_lightness_scale(scene, rgb, mask, inp):
    x = build_slic_input(rgb, mask, SlicParams(input=inp), {"NDVI": scene.ndvi})
    assert 10 < np.ptp(x[mask], axis=0).max() <= 200


def test_missing_index_raster_fails(rgb, mask):
    with pytest.raises(ValueError, match="NDVI"):
        build_slic_input(rgb, mask, SlicParams(input="ndvi"))


def test_circular_hsv_has_no_red_discontinuity():
    near_one = np.array([[[1.0, 0.0, 0.01]]], np.float32)   # H ~ 0.998
    near_zero = np.array([[[1.0, 0.01, 0.0]]], np.float32)  # H ~ 0.002
    assert np.linalg.norm(circular_hsv(near_one) - circular_hsv(near_zero)) < 5


def test_lightness_weight_zero_removes_lightness(rgb, mask):
    assert np.allclose(build_slic_input(rgb, mask, SlicParams(lightness_weight=0))[..., 0], 0)


def test_masked_smoothing_does_not_leak_background():
    x = np.zeros((40, 40, 1), np.float32)
    m = np.zeros((40, 40), bool)
    m[:, 20:] = True
    x[m] = 50.0
    s = smooth_within_mask(x, m, sigma=3)
    np.testing.assert_allclose(s[:, 20:, 0], 50.0, rtol=1e-4)
    assert (s[~m] == 0).all()


def test_n_segments_follows_vegetated_area():
    m = np.zeros((100, 100), bool)
    m[:, :50] = True
    assert n_segments_for(m, SlicParams(target_area=500)) == 10
    m[:] = True
    assert n_segments_for(m, SlicParams(target_area=500)) == 20


def test_stage_pipeline_caches_and_chains(sample, tmp_path):
    pipe = StagePipeline(StageCache(tmp_path))
    cfg = PipelineConfig(slic=SlicParams(target_area=1_500))
    a, b = pipe.superpixels(sample, cfg), pipe.superpixels(sample, cfg)
    assert a.key == b.key
    np.testing.assert_array_equal(a.arrays["labels"], b.arrays["labels"])
    assert len(list((tmp_path / "superpixels").glob("*.npz"))) == 1
    c = pipe.superpixels(sample, cfg.with_(mask=MaskConfig(method=ThresholdMethod.LI)))
    assert c.key != a.key
    assert {"vegetation_fraction", "n_requested", "n_effective"} <= set(a.info)


def test_rgb_index_mask_needs_no_raster(sample):
    st = StagePipeline().mask(sample, MaskConfig(index=VegetationIndex.EXG))
    assert 0.1 < st.info["vegetation_fraction"] < 0.9


def test_index_input_uses_paired_raster(sample):
    st = StagePipeline().superpixels(sample, PipelineConfig(slic=SlicParams(input="ndre", target_area=1_500)))
    assert st.info["n_effective"] > 1


def test_single_segment_when_target_area_exceeds_vegetation(rgb, mask):
    """Regression: skimage returns no labels for n_segments=1 with a mask."""
    p = SlicParams(target_area=int(mask.sum()) * 10)
    r = run_slic(build_slic_input(rgb, mask, p), mask, p)
    assert r.n_requested == 1 and r.n_effective == 1
    assert (r.labels[mask] == 1).all() and (r.labels[~mask] == 0).all()


def test_vegetation_left_unlabelled_by_skimage_becomes_superpixels(monkeypatch):
    """Real images: skimage left 2383 masked pixels at 0 (no seed in those patches)."""
    from tree_detection_cv.segmentation import superpixels as sp

    mask = np.zeros((60, 60), bool)
    mask[:30, :30] = True
    mask[40:45, 40:45] = True                      # isolated patch
    mask[50:52, 5:9] = True                        # another one
    fake = np.where(mask, 1, 0).astype(np.int32)
    fake[40:45, 40:45] = 0
    fake[50:52, 5:9] = 0
    monkeypatch.setattr(sp, "slic", lambda *a, **k: fake.copy())
    r = sp.run_slic(np.ones((60, 60, 3), np.float32), mask, SlicParams(target_area=200))
    assert (r.labels[mask] > 0).all() and (r.labels[~mask] == 0).all()
    assert r.n_filled == 2 and r.filled_pixels == 25 + 8
    assert r.n_effective == 3 and r.info()["n_filled"] == 2
