"""
Registration of the multispectral rasters (NDVI, NDRE) onto the RGB image.

The drone records RGB and multispectral bands with different cameras; the diagnose run found a
systematic offset of ~1-3 px (up to ~20 px on one image) between the RGB and the NDVI raster.

Method (one translation per raster, sub-pixel):
    1. Two independent vegetation proxies are computed from the RGB: ExG and NGRDI.
    2. Phase correlation of each proxy against the raster gives one candidate shift each; the
       zero shift is always a candidate too.
    3. Every candidate is scored by the mean Pearson correlation between the proxies and the
       raster shifted by it. The shift is a Fourier (exact) translation, so no candidate gets an
       advantage from interpolation blur; the correlation is read on a central crop that excludes
       the wrap-around margin.
    4. The best-scoring candidate wins only if it improves the zero-shift score by more than
       `min_gain`; otherwise the raster is left as is.

Applying the chosen shift uses a cubic spline (`scipy.ndimage.shift`, order 3, edge pixels
repeated), which interpolates the original samples.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from scipy import ndimage as ndi
from skimage.registration import phase_cross_correlation

from ..features.vegetation_index import compute_exg, compute_ngrdi

PROXIES = {"exg": compute_exg, "ngrdi": compute_ngrdi}


@dataclass(frozen=True)
class Shift:
    """Translation (rows, cols) that aligns a raster with the RGB, and how it was chosen."""

    dy: float = 0.0
    dx: float = 0.0
    chosen_by: str = "none"
    """Proxy whose candidate won, or "none" when the raster is left as is."""
    gain: float = 0.0
    """Mean proxy correlation of the chosen shift minus that of the zero shift."""
    candidates: dict[str, tuple[float, float, float]] = field(default_factory=dict)
    """name -> (dy, dx, score) for every candidate evaluated, including "none"."""

    @property
    def magnitude(self) -> float:
        return float(math.hypot(self.dy, self.dx))

    @property
    def is_identity(self) -> bool:
        return self.dy == 0.0 and self.dx == 0.0

    def as_tuple(self) -> tuple[float, float]:
        return (round(self.dy, 2), round(self.dx, 2))


def _zscore(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    finite = np.isfinite(v)
    v = np.where(finite, v, np.median(v[finite]) if finite.any() else 0.0)
    return (v - v.mean()) / (v.std() + 1e-12)


def fourier_shift(image: np.ndarray, shift: tuple[float, float]) -> np.ndarray:
    """Exact sub-pixel translation (circular: the wrapped margin must be ignored by the caller)."""
    return np.real(np.fft.ifftn(ndi.fourier_shift(np.fft.fftn(image), shift)))


def _score(proxies: list[np.ndarray], raster_z: np.ndarray, shift: tuple[float, float],
           margin: int) -> float:
    moved = fourier_shift(raster_z, shift) if shift != (0.0, 0.0) else raster_z
    crop = (slice(margin, -margin or None), slice(margin, -margin or None))
    m = moved[crop].ravel()
    return float(np.mean([np.corrcoef(p[crop].ravel(), m)[0, 1] for p in proxies]))


def estimate_shift(rgb: np.ndarray, raster: np.ndarray, max_shift: float = 30.0,
                   min_gain: float = 0.0) -> Shift:
    """
    Shift aligning `raster` (physical NDVI/NDRE, same height/width as `rgb`) with `rgb`.

    max_shift: candidates farther than this (px) are discarded as phase-correlation failures.
    min_gain : minimum improvement of the mean proxy correlation over the zero shift.
    """
    if raster.shape != rgb.shape[:2]:
        raise ValueError(f"raster {raster.shape} and RGB {rgb.shape[:2]} differ in size")
    proxies = {name: _zscore(f(rgb)) for name, f in PROXIES.items()}
    raster_z = _zscore(raster)

    shifts: dict[str, tuple[float, float]] = {"none": (0.0, 0.0)}
    for name, p in proxies.items():
        s, _, _ = phase_cross_correlation(p, raster_z, upsample_factor=10, normalization=None)
        s = (float(s[0]), float(s[1]))
        if math.hypot(*s) <= max_shift:
            shifts[name] = s

    margin = int(math.ceil(max(math.hypot(*s) for s in shifts.values()))) + 2
    plist = list(proxies.values())
    scored = {name: (*s, _score(plist, raster_z, s, margin)) for name, s in shifts.items()}
    best = max(scored, key=lambda k: (scored[k][2], k == "none"))  # ties keep the raster as is
    gain = scored[best][2] - scored["none"][2]
    if best == "none" or gain <= min_gain:
        return Shift(candidates=scored)
    dy, dx, _ = scored[best]
    return Shift(dy, dx, best, round(gain, 5), scored)


def apply_shift(raster: np.ndarray, shift: Shift | tuple[float, float]) -> np.ndarray:
    """Raster translated by `shift` (cubic spline, edge pixels repeated). Identity is a no-op."""
    dy, dx = (shift.dy, shift.dx) if isinstance(shift, Shift) else shift
    if dy == 0.0 and dx == 0.0:
        return raster
    out = ndi.shift(raster.astype(np.float32), (dy, dx), order=3, mode="nearest")
    # the cubic spline can overshoot near sharp edges; keep the original value range
    return np.clip(out, np.nanmin(raster), np.nanmax(raster)).astype(np.float32)
