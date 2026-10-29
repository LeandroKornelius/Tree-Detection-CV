import numpy as np

from tree_detection_cv.data.diagnose import dataset_level_problems, diagnose_pair


def test_clean_uint8_raster_has_no_problem(scene):
    row = diagnose_pair(scene.rgb, scene.encode_uint8(scene.ndvi), "ndvi")
    assert row["ndvi_problem"] == ""
    assert abs(row["ndvi_shift_dy"]) < 0.5 and abs(row["ndvi_shift_dx"]) < 0.5


def test_misregistration_is_measured_not_a_problem(scene):
    """A clean offset is corrected by the pipeline: reported as a shift, not as a problem."""
    shifted = np.roll(scene.encode_uint8(scene.ndvi), 3, axis=1)
    row = diagnose_pair(scene.rgb, shifted, "ndvi")
    assert row["ndvi_problem"] == ""
    assert abs(row["ndvi_shift_dx"] + 3) < 0.5 and row["ndvi_shift_by"] in ("exg", "ngrdi")


def test_colourized_export_is_rejected(scene):
    row = diagnose_pair(scene.rgb, np.zeros(scene.rgb.shape, np.uint8), "ndvi")
    assert "3 bands" in row["ndvi_problem"]


def test_shape_mismatch_is_reported(scene):
    row = diagnose_pair(scene.rgb, scene.encode_uint8(scene.ndvi)[:-2], "ndvi")
    assert "shape" in row["ndvi_problem"]


def test_missing_raster():
    assert diagnose_pair(np.zeros((4, 4, 3), np.uint8), None, "ndre") == {"ndre_problem": "missing"}


def test_per_image_stretched_uint8_is_flagged():
    stretched = [{"ndvi_dtype": "uint8", "ndvi_raw_min": 0, "ndvi_raw_max": 255}] * 10
    assert dataset_level_problems(stretched)
    encoded = [{"ndvi_dtype": "uint8", "ndvi_raw_min": 90, "ndvi_raw_max": 240}] * 10
    assert not dataset_level_problems(encoded)
