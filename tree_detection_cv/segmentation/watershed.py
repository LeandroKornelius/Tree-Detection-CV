"""
Watershed segmentation.

Pipeline:

    NDVI mask -> distance transform of the *solid* mask -> local-maxima markers
    -> watershed flooding the inverted grayscale (bright crown tops are
    basins, dark gaps between crowns are ridges), restricted to the mask

Markers: a lace-like mask (only the bright foliage) has a distance transform a few pixels high
whose peaks follow leaf clusters, not crown centres, so one crown gets several markers and is
over-segmented (with marker-controlled watershed, segments = markers). The distance transform is
therefore computed on the solid crown shape: the mask closed with a disk, its small holes filled,
and the result smoothed. Flooding runs over that solid shape too, so the leaf pieces of one crown
share its label, and the labels are then cut back to the vegetation mask.

With marker_closing_radius=0, marker_max_hole_area=0 and edt_sigma=0 the result is exactly the
original pipeline (distance transform of the raw mask).
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import ConfigDict, Field, validate_call
from scipy import ndimage as ndi
from skimage.color import rgb2gray
from skimage.feature import peak_local_max
from skimage.morphology import disk, remove_small_holes
from skimage.segmentation import relabel_sequential
from skimage.segmentation import watershed as skimage_watershed

from ..config import (
    NDVI_MASK_MIN_OBJECT_SIZE,
    WATERSHED_EDT_SIGMA,
    WATERSHED_MARKER_CLOSING_RADIUS,
    WATERSHED_MARKER_MAX_HOLE_AREA,
    WATERSHED_MIN_DISTANCE,
    WATERSHED_NDVI_METHOD,
)
from ..features.ndvi_mask import compute_ndvi_mask
from ..types.threshold_methods import ThresholdMethod
from ..types.vegetation_index import VegetationIndex
from ..types.watershed_result import WatershedResult


def solid_mask(mask: np.ndarray, closing_radius: int, max_hole_area: int) -> np.ndarray:
    """
    Crown shape behind a lace-like mask: closing with a disk of `closing_radius` px (padded, so
    crowns touching the image border are not eroded), then holes up to `max_hole_area` px
    filled. Never removes mask pixels. Both 0 returns a copy of `mask`.
    """
    solid = mask.copy()
    if closing_radius > 0:
        r = closing_radius
        solid |= ndi.binary_closing(np.pad(mask, r), structure=disk(r))[r:-r, r:-r]
    if max_hole_area > 0:
        solid = remove_small_holes(solid, max_size=max_hole_area)
    return solid


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def segment_watershed(
    rgb: np.ndarray,
    ndvi: np.ndarray,
    ndvi_method: ThresholdMethod = WATERSHED_NDVI_METHOD,
    min_distance: Annotated[int, Field(gt=0)] = WATERSHED_MIN_DISTANCE,
    min_object_size: Annotated[int, Field(gt=0)] | None = NDVI_MASK_MIN_OBJECT_SIZE,
    index: VegetationIndex = VegetationIndex.NDVI,
    marker_closing_radius: Annotated[int, Field(ge=0)] = WATERSHED_MARKER_CLOSING_RADIUS,
    marker_max_hole_area: Annotated[int, Field(ge=0)] = WATERSHED_MARKER_MAX_HOLE_AREA,
    edt_sigma: Annotated[float, Field(ge=0)] = WATERSHED_EDT_SIGMA,
) -> WatershedResult:
    """
    Runs the watershed segmentation pipeline. `ndvi` is the vegetation index raster
    used for the mask, and `index` names which index it holds.

    `marker_closing_radius`, `marker_max_hole_area` and `edt_sigma` shape the mask the markers
    are taken from (see the module docstring); all 0 = the original behaviour.
    """
    ndvi_result = compute_ndvi_mask(
        ndvi, method=ndvi_method, min_object_size=min_object_size, index=index
    )
    mask = ndvi_result.mask
    if not mask.any():
        raise ValueError(f"{index.value} mask is empty; nothing to segment.")

    surface = -rgb2gray(rgb)

    marker_mask = solid_mask(mask, marker_closing_radius, marker_max_hole_area)
    distance = ndi.distance_transform_edt(marker_mask)
    if edt_sigma > 0:
        distance = ndi.gaussian_filter(distance, edt_sigma)
    coords = peak_local_max(
        distance,
        footprint=np.ones((3, 3)),
        labels=marker_mask,
        min_distance=min_distance,
    )
    markers_mask = np.zeros(distance.shape, dtype=bool)
    markers_mask[tuple(coords.T)] = True
    markers, _ = ndi.label(markers_mask)

    labels = skimage_watershed(surface, markers, mask=marker_mask)
    labels[~mask] = 0  # flooded over the solid shape, kept only on vegetation pixels
    labels = relabel_sequential(labels)[0]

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
        marker_mask=marker_mask,
    )
