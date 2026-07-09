"""
Generic scikit-image thresholding algorithms.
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
    Computes a scalar threshold over array using the received method with a fallback option.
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