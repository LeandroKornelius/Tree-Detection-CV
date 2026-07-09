"""
NDVI vegetation mask.

Thresholds an NDVI raster into a boolean vegetation mask. This is a piece of logic shared by the Watershed and SLIC segmentation pipelines.
Both algorithms need to separate vegetation vs. not-vegetation before running their respective pipelines
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import ConfigDict, Field, validate_call
from skimage.morphology import remove_small_objects

from ..types.ndvi_mask_result import NdviMaskResult
from ..types.threshold_methods import ThresholdMethod, compute_threshold


def ensure_ndvi_float(ndvi: np.ndarray) -> np.ndarray:
    """
    Normalizes a raw NDVI raster into float32 values within [-1, 1].
    """
    if np.issubdtype(ndvi.dtype, np.floating):
        return ndvi.astype(np.float32, copy=False)

    if ndvi.dtype == np.uint8:
        return (ndvi.astype(np.float32) / 255.0) * 2.0 - 1.0

    raise TypeError(f"Unsupported NDVI dtype for normalization: {ndvi.dtype}")


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def compute_ndvi_mask(
    ndvi: np.ndarray,
    method: ThresholdMethod = ThresholdMethod.OTSU,
    fallback_method: ThresholdMethod = ThresholdMethod.OTSU,
    min_object_size: Annotated[int, Field(gt=0)] | None = None,
) -> NdviMaskResult:
    """
    Segments vegetation from an NDVI raster.
    """
    ndvi = ensure_ndvi_float(ndvi)
    ndvi = np.squeeze(ndvi)
    if ndvi.ndim != 2:
        raise ValueError(f"Expected a 2D NDVI raster after squeezing, got shape {ndvi.shape}")

    threshold, method_used = compute_threshold(ndvi, method=method, fallback_method=fallback_method)
    mask = ndvi > threshold

    if min_object_size is not None:
        mask = remove_small_objects(mask, min_size=min_object_size)

    return NdviMaskResult(mask=mask, threshold=threshold, method=method_used)