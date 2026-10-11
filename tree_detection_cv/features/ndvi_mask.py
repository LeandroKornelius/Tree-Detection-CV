"""
Vegetation mask.

Thresholds a vegetation index raster (NDVI, NGRDI or VARI) into a boolean vegetation mask. This is a piece of logic shared by the Watershed and SLIC segmentation pipelines.
Both algorithms need to separate vegetation vs. not-vegetation before running their respective pipelines
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import ConfigDict, Field, validate_call
from skimage.morphology import remove_small_objects

from ..types.mask_result import MaskResult
from ..types.threshold_methods import ThresholdMethod
from ..types.vegetation_index import VegetationIndex
from ..features.thresholding import compute_threshold


def ensure_ndvi_float32(ndvi: np.ndarray) -> np.ndarray:
    """
    Normalizes a raw NDVI raster into float32 values within [-1, 1].
    """
    if np.issubdtype(ndvi.dtype, np.floating):
        return ndvi.astype(np.float32, copy=False)

    if ndvi.dtype == np.uint8:
        return (ndvi.astype(np.float32) / 255.0) * 2.0 - 1.0

    raise TypeError(f"Unsupported NDVI dtype for normalization: {ndvi.dtype}")


def normalize_percentile(band: np.ndarray, low: float = 2.0, high: float = 98.0) -> np.ndarray:
    """
    Rescales `band` to [0, 1] using the `low`/`high` percentiles as the min/max clip points.
    """
    vmin = np.nanpercentile(band, low)
    vmax = np.nanpercentile(band, high)
    return np.clip((band - vmin) / (vmax - vmin + 1e-8), 0, 1).astype(np.float32)


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def compute_ndvi_mask(
    ndvi: np.ndarray,
    method: ThresholdMethod = ThresholdMethod.OTSU,
    fallback_method: ThresholdMethod = ThresholdMethod.OTSU,
    min_object_size: Annotated[int, Field(gt=0)] | None = None,
    normalize: bool = False,
    threshold_clip: tuple[float, float] | None = None,
    index: VegetationIndex = VegetationIndex.NDVI,
) -> MaskResult:
    """
    Segments vegetation from a vegetation index raster; `index` names which index `ndvi`
    holds (NDVI by default, or an RGB-only index such as NGRDI/VARI) and is recorded in the result.

    `normalize` rescales the NDVI band to [0, 1] via a 2nd-98th percentile stretch before
    thresholding (matching the reference SLIC pipeline's Otsu calibration). `threshold_clip`
    clips the computed threshold to a (min, max) range, guarding against degenerate histograms;
    it is only meaningful together with `normalize`, since the clip bounds are defined in
    percentile-normalized [0, 1] units.
    """
    ndvi = ensure_ndvi_float32(ndvi)
    ndvi = np.squeeze(ndvi)
    if ndvi.ndim != 2:
        raise ValueError(f"Expected a 2D NDVI raster after squeezing, got shape {ndvi.shape}")

    if normalize:
        ndvi = normalize_percentile(ndvi)

    threshold, method_used = compute_threshold(ndvi, method=method, fallback_method=fallback_method)

    if threshold_clip is not None:
        clip_min, clip_max = threshold_clip
        threshold = float(np.clip(threshold, clip_min, clip_max))

    mask = ndvi >= threshold

    if min_object_size is not None:
        mask = remove_small_objects(mask, max_size=min_object_size)

    return MaskResult(
        index=index,
        mask=mask, 
        threshold=threshold, 
        threshold_method=method_used
    )