"""
Generic scikit-image thresholding algorithms.

Exposes every threshold algorithm behind a single `ThresholdMethod` enum plus
a `compute_threshold` helper with safe fallback. This module knows nothing
about NDVI or grayscale images specifically — it just thresholds arrays —
so both `features/ndvi_mask.py` (NDVI raster) and `segmentation/watershed.py`
(vegetation-only grayscale raster) reuse it instead of duplicating the
try/except/fallback logic.
"""

from enum import Enum

from loguru import logger
import numpy as np
from skimage.filters import (
    threshold_isodata,
    threshold_li,
    threshold_mean,
    threshold_minimum,
    threshold_otsu,
    threshold_triangle,
    threshold_yen,
)


class ThresholdMethod(str, Enum):
    ISODATA = "Isodata"
    LI = "Li"
    MEAN = "Mean"
    MINIMUM = "Minimum"
    OTSU = "Otsu"
    TRIANGLE = "Triangle"
    YEN = "Yen"


THRESHOLD_METHODS = {
    ThresholdMethod.ISODATA: threshold_isodata,
    ThresholdMethod.LI: threshold_li,
    ThresholdMethod.MEAN: threshold_mean,
    ThresholdMethod.MINIMUM: threshold_minimum,
    ThresholdMethod.OTSU: threshold_otsu,
    ThresholdMethod.TRIANGLE: threshold_triangle,
    ThresholdMethod.YEN: threshold_yen,
}


def compute_threshold(
    array: np.ndarray,
    method: ThresholdMethod,
    fallback_method: ThresholdMethod = ThresholdMethod.OTSU,
) -> tuple[float, ThresholdMethod]:
    """
    Computes a scalar threshold over `array` using `method`.

    Some methods assume properties that don't always hold for every scene
    (e.g. `Minimum` expects a bimodal histogram) and raise on some inputs;
    when that happens this logs a warning and falls back to
    `fallback_method` instead of crashing the whole pipeline run.

    Returns
    -------
    (threshold, method_used) — `method_used` differs from `method` only when
    the fallback was triggered.
    """
    threshold_fn = THRESHOLD_METHODS[method]
    try:
        return float(threshold_fn(array)), method
    except Exception as exc:
        if method == fallback_method:
            raise

        logger.warning(
            f"Threshold method '{method.value}' failed ({exc}); "
            f"falling back to '{fallback_method.value}'."
        )
        fallback_fn = THRESHOLD_METHODS[fallback_method]
        return float(fallback_fn(array)), fallback_method