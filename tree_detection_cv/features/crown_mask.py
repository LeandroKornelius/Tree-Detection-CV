"""
Crown mask: vegetation-index raster -> tree-crown mask without non-interest objects (NIOs).

Drop-in replacement for `compute_ndvi_mask` in both pipelines. Unlike it, the decision
thresholds are FIXED instead of inferred from each image's histogram, because per-image
methods (Otsu & co.) always split the image in two classes, even when it holds only one.
Default: the physical NDVI cut, T = 0 (`physical_thresholds`).

Stages (all vectorized, sliding window centred on each pixel):

    1. Window guard     f = fraction of window pixels with VI > T_global
                        f <= mixed_fraction          -> NIO
                        f >= 1 - mixed_fraction      -> candidate
                        otherwise                    -> mixed window (stage 2)
                        (a fraction, not min/max, so one noisy pixel cannot make a
                        homogeneous window "mixed")
    2. Mixed window     VI > max(T_local, T_low) or VI > T_high -> candidate
                        (T_local = gaussian-weighted mean of the window)
    3. Texture          (optional) drop smooth candidates (roads, roofs)
    4. Opening          breaks thin bridges between crowns and NIOs
    5. Core validation  keep a connected component only if it has at least `min_core_size`
                        pixels with VI > T_high
    6. Cleanup          remove small objects, fill small holes

The global thresholds decide WHETHER there is vegetation; the local threshold only decides
WHERE the crown border is, and only in windows that contain a border.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_local
from skimage.morphology import disk

from .ndvi_mask import ensure_ndvi_float32

# 8-connectivity, so crowns touching diagonally form one component
_CONNECTIVITY_8 = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class CrownMaskThresholds:
    """
    Fixed decision thresholds, in the same units as the VI raster (NDVI: [-1, 1]).

    t_low    : per-pixel floor; below it a pixel is never vegetation (low percentile of crowns)
    t_global : separates homogeneous windows from mixed ones
    t_high   : crown core; above it a pixel is almost never an NIO (high percentile of NIOs)
    """

    t_low: float
    t_global: float
    t_high: float

    def __post_init__(self) -> None:
        # Equality is allowed: with well-separated classes calibration collapses to one threshold
        if not (self.t_low <= self.t_global <= self.t_high):
            raise ValueError(
                f"Expected t_low <= t_global <= t_high, got {self.t_low}, {self.t_global}, "
                f"{self.t_high}."
            )

    @classmethod
    def from_json(cls, path: Path) -> "CrownMaskThresholds":
        """Loads thresholds saved as {"thresholds": {"t_low": .., "t_global": .., "t_high": ..}}."""
        data = json.loads(Path(path).read_text())
        return cls(**data["thresholds"])


# NDVI > 0 <=> the pixel reflects more near-infrared than red, the spectral signature of live
# vegetation. It comes from the definition of the index, not from the images.
PHYSICAL_NDVI_THRESHOLD = 0.0


def physical_thresholds(delta: float = 0.05, t_global: float = PHYSICAL_NDVI_THRESHOLD) -> CrownMaskThresholds:
    """
    Fixed thresholds centred on the physical NDVI cut (0): T_low = -delta, T_high = +delta.
    `delta` is the only free parameter and goes into the sensitivity analysis.
    """
    if delta < 0:
        raise ValueError(f"delta must be >= 0, got {delta}")
    return CrownMaskThresholds(t_global - delta, t_global, t_global + delta)


@dataclass
class CrownMaskResult:
    mask: np.ndarray
    thresholds: CrownMaskThresholds
    params: dict
    # Intermediate boolean masks, for the ablation and diagnostic figures
    stages: dict[str, np.ndarray] = field(default_factory=dict)


def _local_std(image: np.ndarray, window: int) -> np.ndarray:
    mean = ndi.uniform_filter(image, window)
    mean_sq = ndi.uniform_filter(image * image, window)
    return np.sqrt(np.clip(mean_sq - mean * mean, 0, None))


def remove_small_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Removes 8-connected components with fewer than `min_size` pixels (skimage-version agnostic)."""
    labels, n = ndi.label(mask, structure=_CONNECTIVITY_8)
    if n == 0:
        return mask.copy()
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[labels]


def fill_small_holes(mask: np.ndarray, max_size: int) -> np.ndarray:
    """Fills background components (4-connected) with at most `max_size` pixels."""
    labels, n = ndi.label(~mask)
    if n == 0:
        return mask.copy()
    sizes = np.bincount(labels.ravel())
    fill = sizes <= max_size
    fill[0] = False
    return mask | fill[labels]


def compute_crown_mask(
    vi: np.ndarray,
    thresholds: CrownMaskThresholds,
    window: int = 151,
    mixed_fraction: float = 0.05,
    opening_radius: int = 2,
    min_core_size: int = 50,
    min_object_size: int | None = 500,
    max_hole_size: int | None = 200,
    texture_image: np.ndarray | None = None,
    texture_window: int = 15,
    texture_min: float | None = None,
    keep_stages: bool = True,
) -> CrownMaskResult:
    """
    Builds the crown mask from a single-band vegetation index (NDVI, NGRDI, VARI, ExG...).

    Args:
        vi              : VI raster. uint8 NDVI from the drone is converted to [-1, 1].
        thresholds      : fixed thresholds from calibration (same index and units as `vi`).
        window          : odd sliding-window side, in px. Larger than a typical crown.
        mixed_fraction  : a window is homogeneous when at most this fraction of its pixels
                          lies on the minority side of T_global.
        opening_radius  : disk radius of the morphological opening (0 disables it).
        min_core_size   : pixels above T_high a component needs to be kept. Smaller than the
                          core of the smallest crown, larger than noise.
        min_object_size : components smaller than this (px) are removed (None disables).
        max_hole_size   : holes up to this size (px) are filled (None disables).
        texture_image   : single-band image for the texture filter, e.g. rgb2gray(rgb).
        texture_window  : window of the local standard deviation, in px.
        texture_min     : candidates with local std below this are dropped (None disables).
        keep_stages     : store intermediate masks in `result.stages`.
    """
    if window % 2 == 0 or window < 3:
        raise ValueError(f"window must be an odd integer >= 3, got {window}")
    if not 0 <= mixed_fraction < 0.5:
        raise ValueError(f"mixed_fraction must be in [0, 0.5), got {mixed_fraction}")

    vi = np.squeeze(ensure_ndvi_float32(vi))
    vi = np.nan_to_num(vi, nan=-1.0)
    if vi.ndim != 2:
        raise ValueError(f"Expected a 2D VI raster, got shape {vi.shape}")

    t = thresholds
    stages: dict[str, np.ndarray] = {}

    # 1. Window guard
    above_fraction = ndi.uniform_filter((vi > t.t_global).astype(np.float32), size=window, mode="reflect")
    homogeneous_nio = above_fraction <= mixed_fraction
    homogeneous_veg = above_fraction >= 1 - mixed_fraction
    mixed = ~(homogeneous_nio | homogeneous_veg)

    # 2. Local threshold, only inside mixed windows. Pixels above T_high are accepted even
    # when below the local mean (e.g. shaded crown part in a window dominated by bright crowns)
    t_local = threshold_local(vi, block_size=window, method="gaussian", mode="reflect")
    local_candidates = mixed & ((vi > np.maximum(t_local, t.t_low)) | (vi > t.t_high))

    candidates = homogeneous_veg | local_candidates
    if keep_stages:
        stages["01_window_nio"] = homogeneous_nio
        stages["02_window_mixed"] = mixed
        stages["03_candidates"] = candidates.copy()

    # 3. Texture filter
    if texture_min is not None:
        if texture_image is None:
            raise ValueError("texture_min was given but texture_image is None")
        texture = _local_std(np.squeeze(texture_image).astype(np.float32), texture_window)
        candidates &= texture >= texture_min
        if keep_stages:
            stages["04_after_texture"] = candidates.copy()

    # 4. Opening: separates NIOs attached to crowns by thin bridges
    if opening_radius > 0:
        candidates = ndi.binary_opening(candidates, structure=disk(opening_radius))
        if keep_stages:
            stages["05_after_opening"] = candidates.copy()

    # 5. Core validation: a component survives only if it has an unambiguous vegetation core,
    # i.e. at least `min_core_size` pixels above T_high (one noisy pixel is not a core)
    labels, n_labels = ndi.label(candidates, structure=_CONNECTIVITY_8)
    core = candidates & (vi > t.t_high)
    core_size = np.bincount(labels[core], minlength=n_labels + 1)
    keep = core_size >= max(min_core_size, 1)
    keep[0] = False
    mask = keep[labels]
    if keep_stages:
        stages["06_after_core_validation"] = mask.copy()

    # 6. Cleanup
    if min_object_size is not None:
        mask = remove_small_components(mask, min_object_size)
    if max_hole_size is not None:
        mask = fill_small_holes(mask, max_hole_size)

    params = {
        "window": window,
        "mixed_fraction": mixed_fraction,
        "opening_radius": opening_radius,
        "min_core_size": min_core_size,
        "min_object_size": min_object_size,
        "max_hole_size": max_hole_size,
        "texture_window": texture_window,
        "texture_min": texture_min,
        **asdict(thresholds),
    }
    return CrownMaskResult(mask=mask, thresholds=thresholds, params=params, stages=stages)