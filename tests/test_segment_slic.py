"""segment_slic (current) vs the experiment stages and vs segment_slic_legacy (TCC1)."""

import numpy as np
import pytest

from tree_detection_cv.config import SLIC_MASK, SLIC_PARAMS
from tree_detection_cv.experiments.config import PipelineConfig
from tree_detection_cv.experiments.stages import StagePipeline
from tree_detection_cv.segmentation.slic import segment_slic, segment_slic_legacy
from tree_detection_cv.types.mask_config import MaskConfig
from tree_detection_cv.types.slic_params import SlicParams
from tree_detection_cv.types.vegetation_index import VegetationIndex


@pytest.fixture(scope="module")
def ndvi_u8(scene):
    return scene.encode_uint8(scene.ndvi)


def test_pipeline_and_experiments_agree(scene, sample, ndvi_u8):
    """The pipeline and the experiments must produce the same superpixels for the same config."""
    r = segment_slic(scene.rgb, ndvi_u8)
    st = StagePipeline().superpixels(sample, PipelineConfig(mask=SLIC_MASK, slic=SLIC_PARAMS))
    np.testing.assert_array_equal(r.labels, st.arrays["labels"])
    np.testing.assert_array_equal(r.ndvi_mask, StagePipeline().mask(sample, SLIC_MASK).arrays["mask"])


def test_masked_rgb_is_unstretched(scene, ndvi_u8):
    r = segment_slic(scene.rgb, ndvi_u8)
    m = r.ndvi_mask
    np.testing.assert_allclose(r.masked_rgb[m], scene.rgb[m] / 255, atol=1e-6)
    assert (r.masked_rgb[~m] == 0).all()


def test_threshold_is_in_ndvi_units(scene, ndvi_u8):
    r = segment_slic(scene.rgb, ndvi_u8)
    soil, crown = np.median(scene.ndvi[scene.gt == 0]), np.median(scene.ndvi[scene.gt > 0])
    assert soil < r.ndvi_threshold < crown
    assert r.info["threshold_method"] == SLIC_MASK.method.value and r.info["n_effective"] == r.n_segments


def test_legacy_threshold_is_in_stretched_units(scene):
    """Documents the TCC1 behaviour: the legacy threshold lives in percentile-stretched [0, 1]
    units, so it does not follow the NDVI values. Shifting every NDVI value by +0.1 moves the
    current (physical) threshold by ~0.1 and leaves the legacy one where it was."""
    enc = scene.encode_uint8
    shifted = np.clip(scene.ndvi + 0.1, -1, 1)
    cur0, cur1 = (segment_slic(scene.rgb, enc(v)).ndvi_threshold for v in (scene.ndvi, shifted))
    leg0, leg1 = (segment_slic_legacy(scene.rgb, enc(v)).ndvi_threshold for v in (scene.ndvi, shifted))
    assert cur1 - cur0 == pytest.approx(0.1, abs=0.02)
    assert abs(leg1 - leg0) < 0.02
    assert segment_slic_legacy(scene.rgb, enc(scene.ndvi)).info == {"legacy": True}


def test_rgb_index_mask(scene, ndvi_u8):
    r = segment_slic(scene.rgb, ndvi_u8, index=VegetationIndex.EXG)
    assert r.vegetation_index is VegetationIndex.EXG and r.n_segments > 1


def test_crown_mask_has_no_threshold_method(scene, ndvi_u8):
    r = segment_slic(scene.rgb, ndvi_u8, mask_config=MaskConfig(kind="crown", crown_window=51))
    assert r.ndvi_method is None and r.info["threshold_method"] == "crown"


def test_index_input_reuses_the_mask_raster_and_requires_others(scene, ndvi_u8):
    r = segment_slic(scene.rgb, ndvi_u8, slic_params=SlicParams(input="ndvi", n_segments=100, target_area=None))
    assert r.n_segments > 1
    with pytest.raises(ValueError, match="NDRE"):
        segment_slic(scene.rgb, ndvi_u8, slic_params=SlicParams(input="ndre", n_segments=100, target_area=None))
    ok = segment_slic(scene.rgb, ndvi_u8, slic_params=SlicParams(input="ndre", n_segments=100, target_area=None),
                      index_rasters={"NDRE": scene.encode_uint8(scene.ndre)})
    assert ok.n_segments > 1
