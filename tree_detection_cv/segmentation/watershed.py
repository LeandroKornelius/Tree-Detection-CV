"""
Watershed segmentation.

Pipeline:

    vegetation index raster (NDVI, NGRDI, VARI or ExG) -> vegetation mask
    -> distance transform of the mask -> local-maxima markers
    -> watershed flooding the inverted grayscale (bright crown tops are
    basins, dark gaps between crowns are ridges), restricted to the mask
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
    VEGETATION_MASK_MIN_OBJECT_SIZE,
    WATERSHED_MIN_DISTANCE,
    WATERSHED_THRESHOLD_METHOD,
)
from ..features.thresholding import ThresholdOverrides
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
    min_object_size: Annotated[int, Field(gt=0)] | None = VEGETATION_MASK_MIN_OBJECT_SIZE,
    index: VegetationIndex = VegetationIndex.NDVI,
    threshold_params: ThresholdOverrides | None = None,
) -> WatershedResult:
    """
    Runs the watershed segmentation pipeline.

    The vegetation mask is built from the raster of `index`. `index_raster` holds
    that raster when it is already computed (required for NDVI); when omitted for an
    RGB-only index, the raster is computed from `rgb`. `threshold_params`
    overrides the threshold method's config parameters (see `compute_vegetation_mask`).
    """
    index_raster = resolve_index_raster(rgb, index_raster, index)

    mask_result = compute_vegetation_mask(
        index_raster,
        method=threshold_method,
        min_object_size=min_object_size,
        index=index,
        threshold_params=threshold_params,
    )

    mask = mask_result.mask
    if not mask.any():
        raise ValueError(f"{index.value} mask is empty; nothing to segment.")

    surface = -rgb2gray(rgb)

    distance = ndi.distance_transform_edt(mask)
    coords = peak_local_max(
        distance,
        footprint=np.ones((3, 3)),
        labels=mask,
        min_distance=min_distance,
    )
    markers_mask = np.zeros(distance.shape, dtype=bool)
    markers_mask[tuple(coords.T)] = True
    markers, _ = ndi.label(markers_mask)

    labels = skimage_watershed(surface, markers, mask=mask)

    return WatershedResult(
        labels=labels,
        n_segments=int(labels.max()),
        n_markers=len(coords),
        vegetation_index=mask_result.index,
        mask=mask,
        threshold=mask_result.threshold,
        threshold_method=mask_result.threshold_method,
        surface=surface,
        distance=distance,
    )
