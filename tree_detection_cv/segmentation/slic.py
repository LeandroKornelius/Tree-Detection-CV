"""
SLIC segmentation.

Pipeline:

    vegetation index raster (NDVI, NGRDI, VARI or ExG) -> vegetation mask
    -> mask applied to RGB -> SLIC superpixels restricted to vegetation pixels
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import ConfigDict, Field, validate_call
from skimage.segmentation import slic as skimage_slic

from ..config import (
    SLIC_COMPACTNESS,
    SLIC_N_SEGMENTS,
    SLIC_SIGMA,
    SLIC_THRESHOLD_METHOD,
    VEGETATION_MASK_NORMALIZE,
    VEGETATION_MASK_THRESHOLD_CLIP,
)
from ..features.thresholding import ThresholdOverrides
from ..features.vegetation_index import resolve_index_raster
from ..features.vegetation_mask import compute_vegetation_mask, normalize_percentile
from ..types.slic_result import SlicResult
from ..types.threshold_methods import ThresholdMethod
from ..types.vegetation_index import VegetationIndex


def normalize_rgb_percentile(rgb: np.ndarray) -> np.ndarray:
    """Rescales each RGB channel independently to [0, 1] via a 2nd-98th percentile stretch."""
    normalized = np.empty(rgb.shape[:2] + (3,), dtype=np.float32)
    for channel in range(3):
        normalized[..., channel] = normalize_percentile(rgb[..., channel].astype(np.float32))
    return normalized


def apply_mask_rgb(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zeroes out every pixel outside `mask`, keeping only the vegetation region."""
    masked = rgb.copy()
    masked[~mask] = 0
    return masked


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def segment_slic(
    rgb: np.ndarray,
    index_raster: np.ndarray | None = None,
    threshold_method: ThresholdMethod = SLIC_THRESHOLD_METHOD,
    n_segments: Annotated[int, Field(gt=0)] = SLIC_N_SEGMENTS,
    compactness: Annotated[float, Field(gt=0)] = SLIC_COMPACTNESS,
    sigma: Annotated[float, Field(ge=0)] = SLIC_SIGMA,
    index: VegetationIndex = VegetationIndex.NDVI,
    threshold_params: ThresholdOverrides | None = None,
    normalize: bool = VEGETATION_MASK_NORMALIZE,
    threshold_clip: tuple[float, float] | None = VEGETATION_MASK_THRESHOLD_CLIP,
) -> SlicResult:
    """
    Runs the SLIC segmentation pipeline.

    The vegetation mask is built from the raster of `index`. `index_raster` holds
    that raster when it is already computed (required for NDVI); when omitted for an
    RGB-only index, the raster is computed from `rgb`. `threshold_params`
    overrides the threshold method's config parameters; `normalize` and `threshold_clip`
    control the percentile stretch and the threshold clip (see `compute_vegetation_mask`).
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

    masked_rgb = apply_mask_rgb(normalize_rgb_percentile(rgb), mask)

    labels = skimage_slic(
        masked_rgb,
        n_segments=n_segments,
        compactness=compactness,
        sigma=sigma,
        mask=mask,
        start_label=1,
    )

    n_segments_found = len(np.unique(labels[labels > 0]))

    return SlicResult(
        labels=labels,
        n_segments=n_segments_found,
        masked_rgb=masked_rgb,
        vegetation_index=mask_result.index,
        mask=mask,
        threshold=mask_result.threshold,
        threshold_method=mask_result.threshold_method,
    )
