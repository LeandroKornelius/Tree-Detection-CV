import numpy as np
import pytest

from tree_detection_cv.data.registration import Shift, apply_shift, estimate_shift, fourier_shift
from tree_detection_cv.experiments.samples import register_sample
from tree_detection_cv.experiments.stages import StagePipeline
from tree_detection_cv.segmentation.slic import segment_slic
from tree_detection_cv.types.mask_config import MaskConfig
from tree_detection_cv.types.vegetation_index import VegetationIndex as VI


@pytest.mark.parametrize("true", [(0.0, 0.0), (2.0, -3.0), (-1.5, 2.5), (12.0, 7.0)])
def test_recovers_known_shift(scene, true):
    """The raster is displaced by `true`; the estimate must be the inverse displacement."""
    moved = fourier_shift(scene.ndvi.astype(np.float64), true)
    s = estimate_shift(scene.rgb, moved)
    assert s.dy == pytest.approx(-true[0], abs=0.3) and s.dx == pytest.approx(-true[1], abs=0.3)
    if true == (0.0, 0.0):
        assert s.is_identity and s.chosen_by == "none"
    else:
        assert s.gain > 0 and s.chosen_by in ("exg", "ngrdi")


def test_registration_restores_alignment(scene):
    moved = fourier_shift(scene.ndvi.astype(np.float64), (3.0, -2.0))
    fixed = apply_shift(moved, estimate_shift(scene.rgb, moved))
    inner = (slice(8, -8), slice(8, -8))
    err_before = np.abs(moved - scene.ndvi)[inner].mean()
    err_after = np.abs(fixed - scene.ndvi)[inner].mean()
    assert err_after < 0.25 * err_before


def test_candidates_beyond_max_shift_are_dropped(scene):
    moved = fourier_shift(scene.ndvi.astype(np.float64), (20.0, 0.0))
    s = estimate_shift(scene.rgb, moved, max_shift=5.0)
    assert all(np.hypot(dy, dx) <= 5.0 for dy, dx, _ in s.candidates.values())


def test_identity_and_clipping():
    r = np.linspace(-1, 1, 100, dtype=np.float32).reshape(10, 10)
    assert apply_shift(r, Shift()) is r
    out = apply_shift(r, (0.5, 0.5))
    assert out.min() >= -1 and out.max() <= 1


def test_registered_sample_changes_cache_identity(scene):
    raw = np.roll(scene.encode_uint8(scene.ndvi), 3, axis=1)
    from tree_detection_cv.experiments.samples import Sample
    s = Sample.from_arrays("syn/x", scene.rgb, {VI.NDVI: raw})
    r = register_sample(s)
    assert r.cache_id != s.cache_id and r.shift_of(VI.NDVI)[1] == pytest.approx(-3, abs=0.3)
    assert r.load_raster(VI.NDVI) is raw                 # raw loader never shifted
    m_raw = StagePipeline().mask(s, MaskConfig()).arrays["mask"]
    m_reg = StagePipeline().mask(r, MaskConfig()).arrays["mask"]
    truth = scene.gt > 0
    assert (m_reg == truth).mean() > (m_raw == truth).mean()


def test_sample_is_picklable(scene):
    import pickle
    s = register_sample(scene.as_sample("syn/p"))
    back = pickle.loads(pickle.dumps(s))
    np.testing.assert_array_equal(back.load_rgb(), s.load_rgb())
    assert back.cache_id == s.cache_id


def test_pipeline_registers_like_the_experiments(scene):
    raw = np.roll(scene.encode_uint8(scene.ndvi), 3, axis=1)
    from tree_detection_cv.config import SLIC_MASK, SLIC_PARAMS
    from tree_detection_cv.experiments.config import PipelineConfig
    from tree_detection_cv.experiments.samples import Sample
    r = segment_slic(scene.rgb, raw, register=True)
    st = StagePipeline().superpixels(register_sample(Sample.from_arrays("syn/y", scene.rgb, {VI.NDVI: raw})),
                                     PipelineConfig(mask=SLIC_MASK, slic=SLIC_PARAMS))
    np.testing.assert_array_equal(r.labels, st.arrays["labels"])
    assert r.info["registration"]["NDVI"]["dx"] == pytest.approx(-3, abs=0.3)
