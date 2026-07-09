"""
Watershed segmentation.

Pipeline, matching `run_watershed()` in notebooks/watershed_ndvi_algs.ipynb:

    NDVI mask -> grayscale restricted to vegetation -> threshold
    binarization -> (grayscale binary AND NDVI mask) -> distance transform
    -> local-maxima markers -> watershed

Two independent thresholding decisions happen here, each with its own
empirically-chosen default, both overridable via `ThresholdMethod`:

1. `ndvi_method` — separates vegetation from background in the NDVI raster
   (delegated to `features.ndvi_mask.compute_ndvi_mask`). Best performer: Li.
2. `gray_method` — binarizes the vegetation-only grayscale image
   (`image_gray[ndvi_mask]`); combined with the NDVI mask via AND before the
   distance transform, exactly as in `run_watershed()`. Best performer:
   Minimum (hardcoded with an Otsu fallback in the source notebook;
   independently confirmed in notebooks/watershed_doc_pt3.ipynb, which
   compared threshold algorithms head-to-head on a grayscale image for this
   exact purpose).
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import ConfigDict, Field, validate_call
from scipy import ndimage as ndi
from skimage.color import rgb2gray
from skimage.feature import peak_local_max
from skimage.segmentation import watershed as skimage_watershed

from ..config import WATERSHED_GRAY_THRESHOLD_METHOD, WATERSHED_MIN_DISTANCE, WATERSHED_NDVI_METHOD
from ..features.ndvi_mask import compute_ndvi_mask
from ..types.threshold_methods import ThresholdMethod, compute_threshold
from ..types.watershed_result import WatershedResult


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def segment_watershed(
    rgb: np.ndarray,
    ndvi: np.ndarray,
    ndvi_method: ThresholdMethod = WATERSHED_NDVI_METHOD,
    gray_method: ThresholdMethod = WATERSHED_GRAY_THRESHOLD_METHOD,
    gray_fallback_method: ThresholdMethod = ThresholdMethod.OTSU,
    min_distance: Annotated[int, Field(gt=0)] = WATERSHED_MIN_DISTANCE,
    min_object_size: Annotated[int, Field(gt=0)] | None = None,
) -> WatershedResult:
    """
    Runs the watershed segmentation pipeline.

    Parameters
    ----------
    rgb: RGB image, shape (H, W, 3).
    ndvi: NDVI raster (any dtype/shape accepted by `compute_ndvi_mask`).
    ndvi_method: threshold algorithm used to build the vegetation mask.
    gray_method: threshold algorithm used to binarize the vegetation-only
        grayscale image (`image_gray[ndvi_mask]`) ahead of the distance
        transform.
    gray_fallback_method: threshold method used if `gray_method` raises
        (e.g. `Minimum` requires a bimodal histogram and can fail on a scene
        with little contrast within the vegetation).
    min_distance: minimum distance (px) enforced between watershed markers.
    min_object_size: forwarded to `compute_ndvi_mask` to denoise the NDVI
        mask; skipped when None.

    Returns
    -------
    WatershedResult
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
        ndvi_method=ndvi_result.method,
        binary_mask=binary_mask,
        gray_threshold=gray_threshold,
        gray_method=gray_method_used,
        distance=distance,
    )
