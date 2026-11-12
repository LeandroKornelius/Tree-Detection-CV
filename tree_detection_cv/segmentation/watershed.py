"""
Watershed segmentation.

Pipeline:

    vegetation index raster (NDVI, NGRDI, VARI or ExG) -> vegetation mask
    -> [optional] grayscale restricted to vegetation -> threshold binarization
       -> segmentation mask = (grayscale binary AND vegetation mask)
    -> distance transform of the segmentation mask -> local-maxima markers
    -> watershed flooding the inverted grayscale (bright crown tops are
    basins, dark gaps between crowns are ridges), restricted to the segmentation mask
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
    VEGETATION_MASK_NORMALIZE,
    VEGETATION_MASK_THRESHOLD_CLIP,
    WATERSHED_MIN_DISTANCE,
    WATERSHED_THRESHOLD_METHOD,
)
from ..features.thresholding import ThresholdOverrides, compute_threshold
from ..features.vegetation_index import resolve_index_raster
from ..features.vegetation_mask import compute_vegetation_mask
from ..types.threshold_methods import ThresholdMethod
from ..types.vegetation_index import VegetationIndex
from ..types.watershed_result import WatershedResult


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def segment_watershed(
    rgb: np.ndarray,
    index_raster: np.ndarray | None = None,
    threshold_method: ThresholdMethod = WATERSHED_THRESHOLD_METHOD,
    min_distance: Annotated[int, Field(gt=0)] = WATERSHED_MIN_DISTANCE,
    gray_threshold_method: ThresholdMethod | None = None,
    gray_fallback_method: ThresholdMethod = ThresholdMethod.OTSU,
    index: VegetationIndex = VegetationIndex.NDVI,
    threshold_params: ThresholdOverrides | None = None,
    normalize: bool = VEGETATION_MASK_NORMALIZE,
    threshold_clip: tuple[float, float] | None = VEGETATION_MASK_THRESHOLD_CLIP,
) -> WatershedResult:
    """
    Runs the watershed segmentation pipeline.

    The vegetation mask is built from the raster of `index`. `index_raster` holds
    that raster when it is already computed (required for NDVI); when omitted for an
    RGB-only index, the raster is computed from `rgb`. `threshold_params`
    overrides the threshold method's config parameters; `normalize` and `threshold_clip`
    control the percentile stretch and the threshold clip (see `compute_vegetation_mask`).

    `gray_threshold_method` enables the grayscale mask: the grayscale of the vegetation
    pixels is thresholded with this global method (falling back to `gray_fallback_method`)
    and intersected with the vegetation mask; markers and flooding are restricted to that
    intersection. None (default) segments the vegetation mask directly.
    """
    index_raster = resolve_index_raster(rgb, index_raster, index)

    mask_result = compute_vegetation_mask(
        index_raster,
        method=threshold_method,
        normalize=normalize,
        threshold_clip=threshold_clip,
        index=index,
        threshold_params=threshold_params,
    )

    mask = mask_result.mask
    if not mask.any():
        raise ValueError(f"{index.value} mask is empty; nothing to segment.")

    gray = rgb2gray(rgb)
    surface = -gray

    gray_mask, gray_threshold, gray_method_used = None, None, None
    segmentation_mask = mask
    if gray_threshold_method is not None:
        # Global threshold over the vegetation pixels only, as the background would bias it
        gray_threshold, gray_method_used = compute_threshold(
            gray[mask], method=gray_threshold_method, fallback_method=gray_fallback_method
        )
        gray_mask = gray > gray_threshold
        segmentation_mask = gray_mask & mask
        if not segmentation_mask.any():
            raise ValueError(f"Grayscale AND {index.value} mask is empty; nothing to segment.")

    distance = ndi.distance_transform_edt(segmentation_mask)
    coords = peak_local_max(
        distance,
        footprint=np.ones((3, 3)),
        labels=segmentation_mask,
        min_distance=min_distance,
    )
    markers_mask = np.zeros(distance.shape, dtype=bool)
    markers_mask[tuple(coords.T)] = True
    markers, _ = ndi.label(markers_mask)

    labels = skimage_watershed(surface, markers, mask=segmentation_mask)

    return WatershedResult(
        labels=labels,
        n_segments=int(labels.max()),
        n_markers=len(coords),
        vegetation_index=mask_result.index,
        mask=mask,
        threshold=mask_result.threshold,
        threshold_method=mask_result.threshold_method,
        gray_mask=gray_mask,
        gray_threshold=gray_threshold,
        gray_threshold_method=gray_method_used,
        segmentation_mask=segmentation_mask,
        surface=surface,
        distance=distance,
    )
