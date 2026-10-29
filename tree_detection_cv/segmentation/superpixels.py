"""
SLIC superpixels restricted to the vegetation mask, with a controlled feature scale.

Why this module exists (all of these were silent in the v5-v19 notebooks):

  * skimage converts ANY 3-channel input to CIELAB (convert2lab defaults to True), including HSV
    or a triplicated NDRE. Here the input is built explicitly and SLIC gets convert2lab=False.
  * skimage (>= 0.19) rescales the input to [0, 1] with the min/max of the masked pixels of EACH
    image before clustering, so a fixed `compactness` meant something different per image, and
    4+ channel inputs were clustered on [0, 1] colour distances. The rescaling is affine and
    global, so passing compactness / amplitude reproduces SLIC on the original scale exactly
    (`skimage_compactness`; tested in tests/test_superpixels.py).
  * Smoothing is a normalized convolution inside the mask: the zeroed background no longer
    darkens crown borders. skimage gets sigma=0.
  * n_segments comes from the vegetated area and a target superpixel size, so scenes with
    different vegetated fractions are segmented at the same scale.

`segment_slic` (segmentation/slic.py) can delegate its SLIC call to `run_slic`.
"""

from __future__ import annotations

import time

import numpy as np
from scipy import ndimage as ndi
from skimage.color import rgb2hsv, rgb2lab
from skimage.segmentation import slic

from ..types.slic_params import SlicInput, SlicParams
from ..types.superpixel_result import SuperpixelResult


def to_unit_rgb(rgb: np.ndarray) -> np.ndarray:
    """RGB to float32 [0, 1] by its dtype range only. No per-channel stretch: a stretch changes the
    colour balance per image, and with it every CIELAB threshold and RGB index downstream."""
    rgb = np.asarray(rgb)[..., :3]
    if np.issubdtype(rgb.dtype, np.integer):
        return (rgb.astype(np.float32) / np.iinfo(rgb.dtype).max).astype(np.float32)
    rgb = rgb.astype(np.float32)
    if rgb.min() < -1e-3 or rgb.max() > 1 + 1e-3:
        raise ValueError(f"float RGB outside [0, 1]: {rgb.min():.3f}-{rgb.max():.3f}")
    return np.clip(rgb, 0, 1)


def weighted_lab(rgb_unit: np.ndarray, lightness_weight: float = 1.0) -> np.ndarray:
    """CIELAB with L* multiplied by `lightness_weight` (same representation the fusion uses)."""
    lab = rgb2lab(rgb_unit).astype(np.float32)
    lab[..., 0] *= lightness_weight
    return lab


def circular_hsv(rgb_unit: np.ndarray, value_weight: float = 1.0) -> np.ndarray:
    """(S cos 2piH, S sin 2piH, w V) x 100. Multiplying by S silences the unstable hue of
    unsaturated (shaded, greyish) pixels."""
    hsv = rgb2hsv(rgb_unit).astype(np.float32)
    angle = 2 * np.pi * hsv[..., 0]
    s, v = hsv[..., 1], hsv[..., 2]
    return 100.0 * np.stack([s * np.cos(angle), s * np.sin(angle), value_weight * v], axis=-1)


def _fill_nan(band: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = band.astype(np.float32).copy()
    bad = ~np.isfinite(out)
    if bad.any():
        out[bad] = np.nanmedian(np.where(mask, out, np.nan))
    return out


def build_slic_input(
    rgb_unit: np.ndarray,
    mask: np.ndarray,
    params: SlicParams,
    indices: dict[str, np.ndarray] | None = None,
) -> np.ndarray:
    """(H, W, C) float32 at the L* scale. `indices` maps "NDVI"/"NDRE" to physical rasters."""
    indices = indices or {}

    def index_band(name: str) -> np.ndarray:
        if name not in indices:
            raise ValueError(f"SLIC input {params.input.value!r} needs the {name} raster")
        return (_fill_nan(indices[name], mask) * params.index_scale)[..., None]

    match params.input:
        case SlicInput.LAB:
            x = weighted_lab(rgb_unit, params.lightness_weight)
        case SlicInput.HSV_CIRCULAR:
            x = circular_hsv(rgb_unit, params.lightness_weight)
        case SlicInput.NDVI | SlicInput.NDRE:
            x = index_band(params.input.required_index)
        case SlicInput.LAB_NDVI:
            x = np.concatenate([weighted_lab(rgb_unit, params.lightness_weight), index_band("NDVI")], axis=-1)
    return x.astype(np.float32)


def smooth_within_mask(x: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing as a normalized convolution: a weighted mean over mask pixels only."""
    if sigma <= 0:
        return x
    m = mask.astype(np.float32)
    weight = np.maximum(ndi.gaussian_filter(m, sigma), 1e-6)
    out = np.empty_like(x)
    for c in range(x.shape[-1]):
        out[..., c] = ndi.gaussian_filter(x[..., c] * m, sigma) / weight
    out[~mask] = 0.0
    return out


def skimage_compactness(x: np.ndarray, mask: np.ndarray, compactness: float) -> float:
    """
    Compensates skimage's internal rescaling x' = (x - min) / a, with a = max - min over every
    channel of the masked pixels. Colour distances shrink by 1/a; dividing the compactness by a
    keeps the colour/space ratio, so the argmin (the superpixels) equals SLIC on x itself.
    """
    amplitude = float(x[mask].max() - x[mask].min())
    return compactness / amplitude if amplitude > 0 else compactness


def n_segments_for(mask: np.ndarray, params: SlicParams) -> int:
    if params.target_area is not None:
        return max(1, int(round(mask.sum() / params.target_area)))
    return int(params.n_segments)


def run_slic(features: np.ndarray, mask: np.ndarray, params: SlicParams) -> SuperpixelResult:
    """SLIC on `features` (from build_slic_input) inside `mask`."""
    if not mask.any():
        raise ValueError("empty vegetation mask: nothing to segment")
    n = n_segments_for(mask, params)
    x = smooth_within_mask(features, mask, params.sigma)
    comp = skimage_compactness(x, mask, params.compactness)
    t0 = time.perf_counter()
    if n == 1:
        # skimage (0.26) returns NO labels for n_segments=1 with a mask: the whole vegetation would
        # silently stay unlabelled. One superpixel = the mask itself.
        labels = mask.astype(np.int32)
    else:
        labels = slic(x, n_segments=n, compactness=comp, sigma=0, slic_zero=params.slic_zero,
                      min_size_factor=params.min_size_factor, convert2lab=False, channel_axis=-1,
                      mask=mask, start_label=1).astype(np.int32)
    elapsed = round(time.perf_counter() - t0, 4)
    labels, n_filled, filled = _label_leftovers(labels, mask)
    return SuperpixelResult(labels, n, int(len(np.unique(labels[labels > 0]))), elapsed, comp,
                            n_filled, filled)


def _label_leftovers(labels: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, int, int]:
    """
    skimage places seeds on a regular grid restricted to the mask, so a vegetation patch that no
    seed falls in (typically an isolated patch smaller than the grid step) stays 0. Every such
    connected patch becomes one superpixel of its own: no vegetation pixel is dropped, and the
    count is reported (n_filled, filled_pixels) instead of being hidden.
    """
    leftover = mask & (labels == 0)
    if not leftover.any():
        return labels, 0, 0
    comps, n = ndi.label(leftover, structure=ndi.generate_binary_structure(2, 2))
    out = labels.copy()
    out[leftover] = comps[leftover] + int(labels.max())
    return out, int(n), int(leftover.sum())
