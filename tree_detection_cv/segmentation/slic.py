"""
SLIC segmentation.

Pipeline (validated in notebooks/pipeline.ipynb):

    NDVI mask -> mask applied to RGB -> SLIC superpixels restricted to
    vegetation pixels

Unlike watershed, SLIC needs no second thresholding step: `skimage.segmentation.slic`
accepts the NDVI mask directly via its `mask=` parameter, so background
pixels are never clustered into superpixels in the first place.
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import ConfigDict, Field, validate_call
from skimage.segmentation import slic as skimage_slic

from ..config import SLIC_COMPACTNESS, SLIC_N_SEGMENTS, SLIC_NDVI_METHOD, SLIC_SIGMA
from ..features.ndvi_mask import compute_ndvi_mask
from ..types.slic_result import SlicResult
from ..types.threshold_methods import ThresholdMethod


def apply_mask_rgb(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zeroes out every pixel outside `mask`, keeping only the vegetation region."""
    masked = rgb.copy()
    masked[~mask] = 0
    return masked


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def segment_slic(
    rgb: np.ndarray,
    ndvi: np.ndarray,
    ndvi_method: ThresholdMethod = SLIC_NDVI_METHOD,
    n_segments: Annotated[int, Field(gt=0)] = SLIC_N_SEGMENTS,
    compactness: Annotated[float, Field(gt=0)] = SLIC_COMPACTNESS,
    sigma: Annotated[float, Field(ge=0)] = SLIC_SIGMA,
    min_object_size: Annotated[int, Field(gt=0)] | None = None,
) -> SlicResult:
    """
    Runs the SLIC segmentation pipeline.

    Parameters
    ----------
    rgb: RGB image, shape (H, W, 3).
    ndvi: NDVI raster (any dtype/shape accepted by `compute_ndvi_mask`).
    ndvi_method: threshold algorithm used to build the vegetation mask.
    n_segments, compactness, sigma: forwarded to `skimage.segmentation.slic`.
    min_object_size: forwarded to `compute_ndvi_mask` to denoise the NDVI
        mask; skipped when None.

    Returns
    -------
    SlicResult
    """
    ndvi_result = compute_ndvi_mask(ndvi, method=ndvi_method, min_object_size=min_object_size)
    masked_rgb = apply_mask_rgb(rgb, ndvi_result.mask)

    labels = skimage_slic(
        masked_rgb,
        n_segments=n_segments,
        compactness=compactness,
        sigma=sigma,
        mask=ndvi_result.mask,
        start_label=1,
    )
    n_segments_found = len(np.unique(labels[labels > 0]))

    return SlicResult(
        labels=labels,
        n_segments=n_segments_found,
        masked_rgb=masked_rgb,
        ndvi_mask=ndvi_result.mask,
        ndvi_threshold=ndvi_result.threshold,
        ndvi_method=ndvi_result.method,
    )