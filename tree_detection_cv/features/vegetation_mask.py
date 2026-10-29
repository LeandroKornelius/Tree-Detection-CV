"""
Vegetation mask from a MaskConfig: one entry point over compute_ndvi_mask (per-image global or
local thresholds), compute_crown_mask (fixed physical NDVI cut) and a fixed threshold (e.g. the
dataset-level one from `pooled_threshold`). Used by segment_slic and by the experiments, so both
compute the mask the same way.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from skimage.morphology import binary_closing, disk, remove_small_objects

from ..types.mask_config import MaskConfig
from ..types.threshold_methods import ThresholdMethod
from .crown_mask import compute_crown_mask, physical_thresholds
from .ndvi_mask import compute_ndvi_mask, ensure_ndvi_float32
from .thresholding import compute_threshold


@dataclass(frozen=True)
class VegetationMask:
    mask: np.ndarray
    threshold: float | np.ndarray
    """Scalar for global methods and the crown cut; per-pixel array for local methods."""
    method: ThresholdMethod | None
    """Threshold method actually used (after fallback); None for kind='crown' and 'fixed'."""
    kind: str = "threshold"

    @property
    def vegetation_fraction(self) -> float:
        return float(self.mask.mean())

    def info(self) -> dict:
        scalar = np.ndim(self.threshold) == 0
        return {"threshold": float(self.threshold) if scalar else None,
                "threshold_method": self.method.value if self.method else self.kind,
                "vegetation_fraction": self.vegetation_fraction}


def compute_vegetation_mask(vi: np.ndarray, cfg: MaskConfig) -> VegetationMask:
    """Mask of a raw vegetation-index raster (NDVI in the drone uint8 encoding is accepted)."""
    if cfg.kind == "crown":
        r = compute_crown_mask(vi, physical_thresholds(cfg.crown_delta), window=cfg.crown_window,
                               min_object_size=cfg.min_object_size, keep_stages=False)
        mask, threshold, method = r.mask, r.thresholds.t_global, None
    elif cfg.kind == "fixed":
        v = np.squeeze(ensure_ndvi_float32(vi))
        mask = np.nan_to_num(v, nan=-np.inf) >= cfg.fixed_threshold
        if cfg.min_object_size is not None:
            mask = remove_small_objects(mask, max_size=cfg.min_object_size)
        threshold, method = float(cfg.fixed_threshold), None
    else:
        r = compute_ndvi_mask(vi, method=cfg.method, fallback_method=ThresholdMethod.OTSU,
                              min_object_size=cfg.min_object_size, normalize=False,
                              threshold_clip=cfg.clip, index=cfg.index)
        mask, threshold, method = r.mask, r.threshold, ThresholdMethod(r.threshold_method)
    if cfg.closing_radius > 0:
        mask = binary_closing(mask, disk(cfg.closing_radius))
    return VegetationMask(np.asarray(mask, dtype=bool), threshold, method, cfg.kind)


def pooled_threshold(rasters: Iterable[np.ndarray], method: ThresholdMethod = ThresholdMethod.OTSU,
                     sample_size: int = 2_000_000, seed: int = 0, per_raster: int | None = None) -> float:
    """
    One global threshold from the pooled values of every raster (same index, same units).

    It needs no physical calibration, only the same encoding in every image (same sensor and
    processing), and it does not force a two-class split per image. The pool is subsampled
    uniformly at random (fixed seed) to `sample_size` values to keep Li/Yen fast.

    per_raster: when set, at most this many finite values are drawn from each raster as it
    arrives (rasters may then be a generator: memory stays O(per_raster x n), not O(pixels)),
    and every image weighs the same in the pooled histogram whatever its size.
    """
    if method.is_local or method.is_multilevel:
        raise ValueError(f"pooled_threshold needs a global method, got {method.value}")
    rng = np.random.default_rng(seed)
    parts = []
    for r in rasters:
        v = np.ravel(np.squeeze(ensure_ndvi_float32(r)))
        v = v[np.isfinite(v)]
        if per_raster is not None and v.size > per_raster:
            v = rng.choice(v, size=per_raster, replace=False)
        parts.append(v)
    pool = np.concatenate(parts) if parts else np.empty(0, np.float32)
    if pool.size == 0:
        raise ValueError("no finite values to threshold")
    if pool.size > sample_size:
        pool = rng.choice(pool, size=sample_size, replace=False)
    threshold, _ = compute_threshold(pool, method=method, fallback_method=ThresholdMethod.OTSU)
    return float(threshold)
