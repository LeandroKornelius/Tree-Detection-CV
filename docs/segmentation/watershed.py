"""
Watershed segmentation.

Pipeline:

    NDVI mask -> markers (one seed per crown) -> watershed flooding the inverted grayscale
    (bright crown tops are basins, dark gaps between crowns are ridges), restricted to the mask

Markers (types.watershed_markers.WatershedMarkers):

    DISTANCE        peaks of the distance transform of the mask, `min_distance` px apart
                    (original behaviour, the default).
    DISTANCE_SOLID  h-maxima of the smoothed distance transform of the solid crown shape.
    BRIGHTNESS      h-maxima of the smoothed grayscale inside the solid crown shape.

Why the solid shape: a lace-like mask (only the bright foliage) has a distance transform a few
pixels high whose peaks follow leaf clusters, not crown centres, so one crown gets several seeds
(over-segmentation). Closing the mask and filling its holes gives one distance peak per compact
crown; h-maxima then keeps two seeds only where there is a real waist between them.
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import ConfigDict, Field, validate_call
from scipy import ndimage as ndi
from skimage.color import rgb2gray
from skimage.feature import peak_local_max
from skimage.morphology import disk, local_maxima, reconstruction, remove_small_holes
from skimage.segmentation import relabel_sequential
from skimage.segmentation import watershed as skimage_watershed

from ..config import (
    NDVI_MASK_MIN_OBJECT_SIZE,
    WATERSHED_MARKER_PARAMS,
    WATERSHED_MARKERS,
    WATERSHED_MIN_DISTANCE,
    WATERSHED_NDVI_METHOD,
)
from ..features.ndvi_mask import compute_ndvi_mask
from ..types.threshold_methods import ThresholdMethod
from ..types.vegetation_index import VegetationIndex
from ..types.watershed_markers import PARAMS_BY_MARKERS, MarkerParams, WatershedMarkers
from ..types.watershed_result import WatershedResult


def solid_shape(mask: np.ndarray, closing_radius: int, max_hole_area: int) -> np.ndarray:
    """Mask closed with a disk and with holes up to `max_hole_area` px filled."""
    if closing_radius > 0:
        r = closing_radius  # padded, so crowns touching the image border are not eroded
        solid = ndi.binary_closing(np.pad(mask, r), structure=disk(r))[r:-r, r:-r]
    else:
        solid = mask.copy()
    if max_hole_area > 0:
        solid = remove_small_holes(solid, max_size=max_hole_area)
    return solid | mask


def resolve_marker_params(
    markers: WatershedMarkers, params: MarkerParams | dict | None
) -> MarkerParams | None:
    """Params model for `markers`: config default, default updated by a dict, or a model."""
    model = PARAMS_BY_MARKERS.get(markers)
    if model is None:
        if params:
            raise TypeError(f"'{markers.value}' markers take min_distance, not marker_params")
        return None
    default = WATERSHED_MARKER_PARAMS.get(markers, model())
    if params is None:
        return default
    if isinstance(params, dict):
        return model.model_validate({**default.model_dump(), **params})
    if not isinstance(params, model):
        raise TypeError(f"'{markers.value}' expects {model.__name__}, got {type(params).__name__}")
    return params


def _h_maxima_markers(field: np.ndarray, region: np.ndarray, h: float) -> np.ndarray:
    """
    One seed per regional maximum of the h-maxima transform R_f(f - h) (Soille, 2003): peaks
    whose dynamic (drop to the saddle linking them to a higher peak) is below `h` are flattened
    into their neighbour, so two peaks stay separate only across a saddle deeper than `h`.
    Unlike thresholding f - R_f(f - h) >= h, two peaks of equal height over a shallow saddle give
    one seed, not two.
    """
    base = float(field[region].min()) if region.any() else 0.0
    f = np.where(region, field, base).astype(np.float64)
    hmax = reconstruction(np.maximum(f - h, base), f, method="dilation")
    peaks = local_maxima(hmax, connectivity=2, allow_borders=True) & region
    markers, _ = ndi.label(peaks, structure=np.ones((3, 3)))
    return markers


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def segment_watershed(
    rgb: np.ndarray,
    ndvi: np.ndarray,
    ndvi_method: ThresholdMethod = WATERSHED_NDVI_METHOD,
    min_distance: Annotated[int, Field(gt=0)] = WATERSHED_MIN_DISTANCE,
    min_object_size: Annotated[int, Field(gt=0)] | None = NDVI_MASK_MIN_OBJECT_SIZE,
    index: VegetationIndex = VegetationIndex.NDVI,
    markers: WatershedMarkers = WATERSHED_MARKERS,
    marker_params: MarkerParams | dict | None = None,
) -> WatershedResult:
    """
    Runs the watershed segmentation pipeline. `ndvi` is the vegetation index raster
    used for the mask, and `index` names which index it holds.

    `markers` picks how seeds are placed; `min_distance` applies to DISTANCE only and
    `marker_params` (a params model, a dict of overrides, or None for the config defaults)
    to DISTANCE_SOLID / BRIGHTNESS.
    """
    params = resolve_marker_params(markers, marker_params)
    ndvi_result = compute_ndvi_mask(
        ndvi, method=ndvi_method, min_object_size=min_object_size, index=index
    )
    mask = ndvi_result.mask
    if not mask.any():
        raise ValueError(f"{index.value} mask is empty; nothing to segment.")

    gray = rgb2gray(rgb[..., :3])
    surface = -gray

    if markers is WatershedMarkers.DISTANCE:
        flood_mask = mask
        distance = ndi.distance_transform_edt(mask)
        field = distance
        coords = peak_local_max(
            distance,
            footprint=np.ones((3, 3)),
            labels=mask,
            min_distance=min_distance,
        )
        markers_mask = np.zeros(distance.shape, dtype=bool)
        markers_mask[tuple(coords.T)] = True
        seeds, _ = ndi.label(markers_mask)
    else:
        assert params is not None
        flood_mask = solid_shape(mask, params.closing_radius, params.max_hole_area)
        distance = ndi.distance_transform_edt(flood_mask)
        if markers is WatershedMarkers.DISTANCE_SOLID:
            field = ndi.gaussian_filter(distance, params.sigma) if params.sigma else distance
        else:
            field = ndi.gaussian_filter(gray, params.sigma) if params.sigma else gray
        seeds = _h_maxima_markers(field, flood_mask, params.h)

    labels = skimage_watershed(surface, seeds, mask=flood_mask)
    if flood_mask is not mask:
        labels[~mask] = 0  # flooded over the solid shape, kept only on vegetation pixels
    labels = relabel_sequential(labels)[0]

    return WatershedResult(
        labels=labels,
        n_segments=int(labels.max()),
        n_markers=int(seeds.max()),
        vegetation_index=ndvi_result.index,
        ndvi_mask=mask,
        ndvi_threshold=ndvi_result.threshold,
        ndvi_method=ndvi_result.threshold_method,
        surface=surface,
        distance=distance,
        markers_method=markers,
        marker_mask=flood_mask,
        marker_field=field,
    )
