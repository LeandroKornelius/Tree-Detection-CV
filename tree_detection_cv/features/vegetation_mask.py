"""
Vegetation mask.

Thresholds a single-band vegetation index raster (NDVI, NGRDI, VARI or ExG; higher values
= more vegetation) into a boolean vegetation mask. This is a piece of logic shared by the
Watershed and SLIC segmentation pipelines.
Both algorithms need to separate vegetation vs. not-vegetation before running their respective pipelines
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import ConfigDict, Field, validate_call

from ..types.mask_result import MaskResult
from ..types.threshold_methods import ThresholdMethod
from ..types.vegetation_index import VegetationIndex
from ..features.thresholding import ThresholdOverrides, compute_threshold


def ensure_float32(index_raster: np.ndarray) -> np.ndarray:
    """
    Converts a vegetation index raster to float32.

    Float rasters keep their values. uint8 rasters are assumed to be 8-bit encoded
    NDVI and are mapped from [0, 255] back to [-1, 1].
    """
    if np.issubdtype(index_raster.dtype, np.floating):
        return index_raster.astype(np.float32, copy=False)

    if index_raster.dtype == np.uint8:
        return (index_raster.astype(np.float32) / 255.0) * 2.0 - 1.0

    raise TypeError(f"Unsupported vegetation index dtype for normalization: {index_raster.dtype}")


def normalize_percentile(band: np.ndarray, low: float = 2.0, high: float = 98.0) -> np.ndarray:
    """
    Rescales `band` to [0, 1] using the `low`/`high` percentiles as the min/max clip points.
    """
    vmin = np.nanpercentile(band, low)
    vmax = np.nanpercentile(band, high)
    return np.clip((band - vmin) / (vmax - vmin + 1e-8), 0, 1).astype(np.float32)


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def compute_vegetation_mask(
    index_raster: np.ndarray,
    method: ThresholdMethod = ThresholdMethod.OTSU,
    fallback_method: ThresholdMethod = ThresholdMethod.OTSU,
    normalize: bool = False,
    threshold_clip: tuple[float, float] | None = None,
    index: VegetationIndex = VegetationIndex.NDVI,
    threshold_params: ThresholdOverrides | None = None,
) -> MaskResult:
    """
    Segments vegetation from a vegetation index raster; `index` names which index
    `index_raster` holds (NDVI by default, or an RGB-only index such as NGRDI/VARI/ExG)
    and is recorded in the result.

    `normalize` rescales the raster to [0, 1] via a 2nd-98th percentile stretch before
    thresholding (matching the reference SLIC pipeline's Otsu calibration). `threshold_clip`
    clips the computed threshold to a (min, max) range, guarding against degenerate histograms;
    it requires `normalize`, since the clip bounds are defined in percentile-normalized [0, 1]
    units. For local methods it is applied per pixel.

    `threshold_params` replaces the config parameters of a method for this call (e.g. window
    sizes rescaled to another GSD). For multi-level methods the highest threshold is used, so
    the mask keeps only the top class (crowns), not low vegetation.
    """
    if threshold_clip is not None:
        if not normalize:
            raise ValueError("threshold_clip is in normalized [0, 1] units; it requires normalize=True")
        if not 0.0 <= threshold_clip[0] < threshold_clip[1] <= 1.0:
            raise ValueError(f"threshold_clip must satisfy 0 <= min < max <= 1, got {threshold_clip}")

    index_raster = ensure_float32(index_raster)
    index_raster = np.squeeze(index_raster)
    if index_raster.ndim != 2:
        raise ValueError(
            f"Expected a 2D {index.value} raster after squeezing, got shape {index_raster.shape}"
        )

    if normalize:
        index_raster = normalize_percentile(index_raster)

    threshold, method_used = compute_threshold(
        index_raster, method=method, fallback_method=fallback_method, overrides=threshold_params
    )
    if method_used.is_multilevel:
        threshold = float(np.max(threshold))

    if threshold_clip is not None:
        clip_min, clip_max = threshold_clip
        threshold = np.clip(threshold, clip_min, clip_max)
        if np.ndim(threshold) == 0:
            threshold = float(threshold)

    mask = index_raster >= threshold

    return MaskResult(
        index=index,
        mask=mask,
        threshold=threshold,
        threshold_method=method_used
    )
