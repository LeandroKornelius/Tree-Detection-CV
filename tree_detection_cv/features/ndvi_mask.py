"""
NDVI vegetation mask.

Thresholds an NDVI raster into a boolean vegetation mask. This is the single
piece of logic shared by the Watershed and SLIC segmentation pipelines: both
start from "vegetation vs. not-vegetation", they just do different things
with the mask afterwards.

The threshold algorithm is injected via `ThresholdMethod` (see
`..types.threshold_methods`) instead of hardcoded, so the two pipelines can
each pin the method that performed best for them empirically while still
allowing head-to-head comparisons against the other `skimage` methods for
the report.

Convention (matches both exploration notebooks): a pixel is vegetation when
`ndvi > threshold`.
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

    NDVI rasters in this dataset are exported either as native floating point
    (already in [-1, 1]) or rescaled to 8-bit ([0, 255]) using
    `ndvi_real = pixel / 255 * 2 - 1` (the convention used in
    `watershed_ndvi_algs.ipynb`). This function detects which case applies
    from the dtype and normalizes accordingly, so callers never have to
    remember to do it themselves before thresholding.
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

    Parameters
    ----------
    ndvi: NDVI raster, 2D (or 3D with a single band). Any dtype accepted by
        `ensure_ndvi_float` (float already in [-1, 1], or uint8 [0, 255]).
    method: `skimage` thresholding algorithm used to split vegetation from
        background. Use `config.WATERSHED_NDVI_METHOD` / `config.SLIC_NDVI_METHOD`
        for the values validated for each pipeline, or any other
        `ThresholdMethod` member to compare alternatives.
    fallback_method: threshold method used if `method` raises. Defaults to
        Otsu, which is the most robust general-purpose method in `skimage`.
    min_object_size: if set, removes connected vegetation blobs smaller than
        this many pixels (denoises sub-canopy/grass speckle, as done in
        `pipeline.ipynb`). Skipped when None.

    Returns
    -------
    NdviMaskResult(mask, threshold, method)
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