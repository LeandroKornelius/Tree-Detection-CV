"""
SLIC segmentation.

Pipeline:

    NDVI mask -> mask applied to RGB -> SLIC superpixels restricted to
    vegetation pixels
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import ConfigDict, Field, validate_call
from skimage.segmentation import slic as skimage_slic

from ..config import (
    NDVI_MASK_MIN_OBJECT_SIZE,
    SLIC_COMPACTNESS,
    SLIC_N_SEGMENTS,
    SLIC_NDVI_METHOD,
    SLIC_NDVI_OTSU_CLIP_MAX,
    SLIC_NDVI_OTSU_CLIP_MIN,
    SLIC_SIGMA,
)
from ..features.ndvi_mask import compute_ndvi_mask, normalize_percentile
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
    ndvi: np.ndarray,
    ndvi_method: ThresholdMethod = SLIC_NDVI_METHOD,
    n_segments: Annotated[int, Field(gt=0)] = SLIC_N_SEGMENTS,
    compactness: Annotated[float, Field(gt=0)] = SLIC_COMPACTNESS,
    sigma: Annotated[float, Field(ge=0)] = SLIC_SIGMA,
    min_object_size: Annotated[int, Field(gt=0)] | None = NDVI_MASK_MIN_OBJECT_SIZE,
    index: VegetationIndex = VegetationIndex.NDVI,
) -> SlicResult:
    """
    Runs the SLIC segmentation pipeline. `ndvi` is the vegetation index raster
    used for the mask, and `index` names which index it holds.
    """
    ndvi_result = compute_ndvi_mask(
        ndvi,
        method=ndvi_method,
        min_object_size=min_object_size,
        normalize=True,
        threshold_clip=(SLIC_NDVI_OTSU_CLIP_MIN, SLIC_NDVI_OTSU_CLIP_MAX),
        index=index,
    )
    masked_rgb = apply_mask_rgb(normalize_rgb_percentile(rgb), ndvi_result.mask)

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
        vegetation_index=ndvi_result.index,
        ndvi_mask=ndvi_result.mask,
        ndvi_threshold=ndvi_result.threshold,
        ndvi_method=ndvi_result.threshold_method,
    )