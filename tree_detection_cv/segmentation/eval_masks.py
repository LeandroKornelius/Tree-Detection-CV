"""
Vegetation masks shared by the evaluation scripts (evaluate_idtrees, evaluate_oamtcd,
evaluate_coco): vegetation index -> threshold -> boolean mask.

Indices
    ndvi    (NIR - R) / (NIR + R), from a NIR raster passed in (e.g. NEON hyperspectral)
    ngrdi   (G - R) / (G + R)
    vari    (G - R) / (G + R - B)
    exg     2g - r - b on chromatic coordinates
    (RGB indices use the project's implementations in features/vegetation_index.py)

Thresholds
    global  one value per image from the histogram of the valid pixels: Otsu, Li, Triangle, Yen,
            ISODATA, Mean, Minimum (features/thresholding.py, i.e. scikit-image)
    fixed0  T = 0, only for indices where 0 has a physical meaning (NDVI: NIR = red;
            NGRDI and VARI: G = R). Not for ExG.
    local   one value per PIXEL from its neighbourhood (scikit-image threshold_local, Sauvola,
            Niblack). The window is given in METRES and converted with the GSD, so it means the
            same thing at 2 cm and at 10 cm. It should be larger than a crown: a window inside a
            single crown splits the crown itself into "above" and "below" its local mean.

No-data pixels (valid = False) are excluded from the global histograms; for the local methods
they are filled with the median of the valid pixels and excluded from the mask afterwards.
"""

from __future__ import annotations

from collections.abc import Iterator
import re

import numpy as np
from scipy import ndimage as ndi

GLOBAL_THRESHOLDS = ("otsu", "li", "triangle", "yen", "isodata", "mean", "minimum")
LOCAL_THRESHOLDS = ("local", "sauvola", "niblack")
FIXED_ZERO_INDICES = ("ndvi", "ngrdi", "vari")
RGB_INDICES = ("ngrdi", "vari", "exg")
ALL_INDICES = ("ndvi", *RGB_INDICES)


def remove_small_components(mask: np.ndarray, min_size: int) -> np.ndarray:
    labels, n = ndi.label(mask)
    if n == 0 or min_size <= 1:
        return mask
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[labels]


def compute_index(name: str, rgb: np.ndarray, nir_red: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    if name == "ndvi":
        if nir_red is None:
            raise ValueError("NDVI needs a NIR band; this dataset is RGB only")
        nir, red = (b.astype(np.float32) for b in nir_red)
        den = nir + red
        return np.divide(nir - red, den, out=np.zeros_like(den), where=den != 0).astype(np.float32)
    from ..features.vegetation_index import compute_exg, compute_ngrdi, compute_vari

    return {"ngrdi": compute_ngrdi, "vari": compute_vari, "exg": compute_exg}[name](rgb).astype(np.float32)


def threshold_li_safe(values: np.ndarray, relative_tolerance: float = 1e-4) -> float:
    """
    Li's minimum cross-entropy threshold with an explicit stopping tolerance.

    scikit-image's threshold_li iterates until two successive thresholds differ by less than
    half the smallest gap between distinct values. On large float images that gap is tiny and
    the iteration can oscillate forever at the rounding limit (it hung on OAM-TCD tile 264).
    A tolerance relative to the value range gives the same threshold to 1e-4 of the range.
    """
    from skimage.filters import threshold_li

    values = np.asarray(values, dtype=np.float64).ravel()
    span = float(values.max() - values.min())
    if span == 0:
        return float(values[0])
    return float(threshold_li(values, tolerance=span * relative_tolerance))


def _local_params(method, window_px: int):
    """Config defaults of the local method with the window replaced by window_px."""
    from ..features.thresholding import default_params

    base = default_params()[method]
    fields = getattr(type(base), "model_fields", {})
    for key in ("block_size", "window_size"):
        if key in fields:
            return base.model_copy(update={key: window_px}), key
    return base, None


def vegetation_masks(
    rgb: np.ndarray,
    valid: np.ndarray,
    gsd: float,
    indices: list[str],
    global_thresholds: list[str] = list(GLOBAL_THRESHOLDS),
    local_thresholds: list[str] = ["local"],
    local_window_m: list[float] = [10.0],
    fixed_zero: bool = True,
    sigma: float = 1.0,
    min_object_m2: float = 1.0,
    nir_red: tuple[np.ndarray, np.ndarray] | None = None,
    log=None,
) -> Iterator[tuple[str, str, float, np.ndarray]]:
    """Yields (index, threshold label, threshold value or local mean, mask) for every combination."""
    from ..features.thresholding import compute_threshold
    from ..types.threshold_methods import ThresholdMethod

    min_object_px = int(round(min_object_m2 / gsd**2))
    for name in indices:
        vi = compute_index(name, rgb, nir_red)
        if sigma > 0:
            vi = ndi.gaussian_filter(vi, sigma)
        values = vi[valid]
        if values.size == 0:
            return

        options: list[tuple[str, str, float | None]] = [(t, "global", None) for t in global_thresholds]
        if fixed_zero and name in FIXED_ZERO_INDICES:
            options.append(("fixed0", "fixed", None))
        for t in local_thresholds:
            for w in local_window_m:
                options.append((t, "local", w))

        filled = None
        for method_name, kind, window_m in options:
            label = method_name if window_m is None else f"{method_name}_{window_m:g}m"
            try:
                if kind == "fixed":
                    threshold = 0.0
                    above = vi > 0.0
                elif kind == "global" and method_name == "li":
                    threshold = threshold_li_safe(values)
                    above = vi > threshold
                elif kind == "global":
                    method = ThresholdMethod[method_name.upper()]
                    t, _ = compute_threshold(values, method=method, fallback_method=method)
                    threshold = float(np.asarray(t).ravel()[0])
                    above = vi > threshold
                else:
                    method = ThresholdMethod[method_name.upper()]
                    window_px = max(3, int(round(window_m / gsd)) | 1)  # odd, >= 3
                    params, key = _local_params(method, window_px)
                    if key is None and log is not None:
                        log.warning(f"{method_name}: window parameter not found, using the config default")
                    if filled is None:
                        filled = np.where(valid, vi, np.median(values)).astype(np.float32)
                    t, _ = compute_threshold(filled, method=method, fallback_method=method,
                                             overrides={method: params})
                    t = np.asarray(t)
                    threshold = float(np.mean(t[valid])) if t.ndim == 2 else float(t.ravel()[0])
                    above = vi > t
            except Exception as exc:  # e.g. threshold_minimum without two peaks
                if log is not None:
                    log.debug(f"{name} {label}: {exc}")
                continue
            yield name, label, threshold, remove_small_components(above & valid, min_object_px)


# ══════════════════════════════════════════════════════════════════════════════
# Hyperspectral (NEON) -> red / NIR bands
# ══════════════════════════════════════════════════════════════════════════════


def band_wavelengths(src) -> list[float] | None:
    """Wavelength (nm) of every band from the GeoTIFF descriptions or tags, if present."""
    out = []
    for i in range(1, src.count + 1):
        text = " ".join(filter(None, [src.descriptions[i - 1] or "", *map(str, src.tags(i).values())]))
        nums = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)]
        nm = next((x for x in nums if 350 <= x <= 2600), None)
        if nm is None:
            nm = next((x * 1000 for x in nums if 0.35 <= x <= 2.6), None)  # micrometres
        if nm is None:
            return None
        out.append(nm)
    return out


def read_red_nir(path, red_band: int | None, nir_band: int | None, shape: tuple[int, int]):
    """
    Red and NIR bands (1-based indices, or nearest to 650 / 860 nm when the file carries
    wavelengths), bilinearly resampled to `shape` (the RGB grid).
    """
    import rasterio
    from skimage.transform import resize

    with rasterio.open(path) as src:
        if red_band is None or nir_band is None:
            wl = band_wavelengths(src)
            if wl is None:
                raise ValueError(f"{path}: no wavelength metadata; pass --hsi-red-band and --hsi-nir-band")
            red_band = int(np.argmin(np.abs(np.array(wl) - 650))) + 1
            nir_band = int(np.argmin(np.abs(np.array(wl) - 860))) + 1
        red = src.read(red_band).astype(np.float32)
        nir = src.read(nir_band).astype(np.float32)
    up = lambda a: resize(a, shape, order=1, preserve_range=True, anti_aliasing=False).astype(np.float32)
    return up(nir), up(red)