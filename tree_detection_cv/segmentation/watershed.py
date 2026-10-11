"""
Watershed segmentation.

Pipeline:

    NDVI mask -> distance transform of the mask -> local-maxima markers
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
    NDVI_MASK_MIN_OBJECT_SIZE,
    WATERSHED_MIN_DISTANCE,
    WATERSHED_NDVI_METHOD,
)
from ..features.ndvi_mask import compute_ndvi_mask
from ..types.threshold_methods import ThresholdMethod
from ..types.vegetation_index import VegetationIndex
from ..types.watershed_result import WatershedResult


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def segment_watershed(
    rgb: np.ndarray,
    ndvi: np.ndarray,
    ndvi_method: ThresholdMethod = WATERSHED_NDVI_METHOD,
    min_distance: Annotated[int, Field(gt=0)] = WATERSHED_MIN_DISTANCE,
    min_object_size: Annotated[int, Field(gt=0)] | None = NDVI_MASK_MIN_OBJECT_SIZE,
    index: VegetationIndex = VegetationIndex.NDVI,
) -> WatershedResult:
    """
    Runs the watershed segmentation pipeline. `ndvi` is the vegetation index raster
    used for the mask, and `index` names which index it holds.
    """
    ndvi_result = compute_ndvi_mask(
        ndvi, method=ndvi_method, min_object_size=min_object_size, index=index
    )
    mask = ndvi_result.mask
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
        vegetation_index=ndvi_result.index,
        ndvi_mask=mask,
        ndvi_threshold=ndvi_result.threshold,
        ndvi_method=ndvi_result.threshold_method,
        surface=surface,
        distance=distance,
    )
