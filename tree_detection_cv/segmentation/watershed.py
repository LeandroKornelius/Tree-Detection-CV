"""
Watershed segmentation.

Pipeline:

    NDVI mask -> grayscale restricted to vegetation -> threshold
    binarization -> (grayscale binary AND NDVI mask) -> distance transform
    -> local-maxima markers -> watershed
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import ConfigDict, Field, validate_call
from scipy import ndimage as ndi
from skimage.color import rgb2gray
from skimage.feature import peak_local_max
from skimage.segmentation import watershed as skimage_watershed

from ..config import (
    NDVI_MASK_MIN_OBJECT_SIZE,
    WATERSHED_GRAY_THRESHOLD_METHOD,
    WATERSHED_MIN_DISTANCE,
    WATERSHED_NDVI_METHOD,
)
from ..features.ndvi_mask import compute_ndvi_mask
from ..types.threshold_methods import ThresholdMethod
from ..types.watershed_result import WatershedResult
from ..features.thresholding import compute_threshold


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def segment_watershed(
    rgb: np.ndarray,
    ndvi: np.ndarray,
    ndvi_method: ThresholdMethod = WATERSHED_NDVI_METHOD,
    gray_method: ThresholdMethod = WATERSHED_GRAY_THRESHOLD_METHOD,
    gray_fallback_method: ThresholdMethod = ThresholdMethod.OTSU,
    min_distance: Annotated[int, Field(gt=0)] = WATERSHED_MIN_DISTANCE,
    min_object_size: Annotated[int, Field(gt=0)] | None = NDVI_MASK_MIN_OBJECT_SIZE,
) -> WatershedResult:
    """
    Runs the watershed segmentation pipeline.
    """
    ndvi_result = compute_ndvi_mask(ndvi, method=ndvi_method, min_object_size=min_object_size)

    gray = rgb2gray(rgb)
    vegetation_gray = gray[ndvi_result.mask]
    if vegetation_gray.size == 0:
        raise ValueError("NDVI mask is empty; cannot compute the grayscale threshold.")

    gray_threshold, gray_method_used = compute_threshold(
        vegetation_gray, method=gray_method, fallback_method=gray_fallback_method
    )
    binary_mask = (gray > gray_threshold) & ndvi_result.mask

    distance = ndi.distance_transform_edt(binary_mask)
    coords = peak_local_max(
        distance,
        footprint=np.ones((3, 3)),
        labels=binary_mask,
        min_distance=min_distance,
    )
    markers_mask = np.zeros(distance.shape, dtype=bool)
    markers_mask[tuple(coords.T)] = True
    markers, _ = ndi.label(markers_mask)

    labels = skimage_watershed(-distance, markers, mask=binary_mask)

    return WatershedResult(
        labels=labels,
        n_segments=int(labels.max()),
        n_markers=len(coords),
        ndvi_mask=ndvi_result.mask,
        ndvi_threshold=ndvi_result.threshold,
        ndvi_method=ndvi_result.threshold_method,
        binary_mask=binary_mask,
        gray_threshold=gray_threshold,
        gray_method=gray_method_used,
        distance=distance,
    )
