"""
Reference-free (unsupervised) quality measures of a segmentation and of a vegetation mask.

None of them says whether a segment IS a crown. They measure properties a good crown
segmentation should have and are validated against ground truth on synthetic canopies in
experiment E0 before being used on the real images.

Segmentations (labels: 0 = background, ignored everywhere):
    explained_variation  1 - within-segment / total sum of squares (Moore et al., 2008). Grows
                         with the number of segments: compare only at similar segment counts.
    weighted_variance    area-weighted mean within-segment variance (Espindola et al., 2006;
                         Johnson & Xie, 2011): low = homogeneous segments (rises with merging).
    local_variance       unweighted mean within-segment std: the ESP 'local variance' (Dragut et
                         al., 2010); its rate of change across scales peaks at object scales.
    morans_i             Moran's I of segment means over adjacent segments (same references):
                         high = neighbours alike, i.e. over-segmentation (falls with merging).
    global_score         Johnson & Xie (2011): weighted variance and Moran's I min-max normalised
                         across the segmentations being compared, summed; LOWER is better.
    boundary_contrast    mean gradient of L* on internal segment boundaries / on segment
                         interiors: > 1 when boundaries follow image edges.
    variation_of_information  distance between two partitions of the same pixels (Meila, 2007).
Masks:
    mask_metrics         vegetated fraction and fragmentation (components, holes, edge density).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ..segmentation.fusion._regions import adjacent_pairs, lab_features, smooth_within

_CROSS = ndi.generate_binary_structure(2, 1)


# ── per-segment moments ───────────────────────────────────────────────────────

def _moments(features: np.ndarray, labels: np.ndarray):
    """Count, per-channel mean and per-channel sum of squared deviations of every label (index =
    label; index 0 unused) plus the global mean over all labelled pixels."""
    f = features if features.ndim == 3 else features[..., None]
    sel = labels > 0
    lab = labels[sel].ravel()
    x = f[sel].reshape(-1, f.shape[-1]).astype(np.float64)
    size = int(labels.max()) + 1
    n = np.bincount(lab, minlength=size).astype(np.float64)
    s = np.stack([np.bincount(lab, x[:, c], minlength=size) for c in range(x.shape[1])], 1)
    s2 = np.stack([np.bincount(lab, x[:, c] ** 2, minlength=size) for c in range(x.shape[1])], 1)
    nz = np.maximum(n, 1)[:, None]
    mean = s / nz
    ss = np.maximum(s2 - s * mean, 0.0)                       # sum of squared deviations
    return n, mean, ss, x.mean(axis=0), x


def explained_variation(features: np.ndarray, labels: np.ndarray) -> float:
    n, mean, ss, grand, x = _moments(features, labels)
    total = float(((x - grand) ** 2).sum())
    return float(1.0 - ss.sum() / total) if total > 0 else 1.0


def weighted_variance(features: np.ndarray, labels: np.ndarray) -> float:
    """Area-weighted mean of the within-segment variance, averaged over channels."""
    n, mean, ss, _, _ = _moments(features, labels)
    ok = n > 0
    return float((ss[ok].sum(axis=1) / ss.shape[1]).sum() / n[ok].sum())


def mean_segment_std(features: np.ndarray, labels: np.ndarray) -> float:
    """Unweighted mean over segments of the within-segment standard deviation (channel mean):
    the 'local variance' of the ESP scale tool (Dragut et al., 2010, IJGIS 24(6))."""
    n, _, ss, _, _ = _moments(features, labels)
    ok = n > 0
    return float(np.sqrt(ss[ok] / n[ok, None]).mean(axis=1).mean())


def morans_i(features: np.ndarray, labels: np.ndarray) -> float:
    """Moran's I of segment means, binary rook adjacency, averaged over channels."""
    n, mean, _, _, _ = _moments(features, labels)
    present = np.flatnonzero(n > 0)
    pairs = adjacent_pairs(labels)
    if len(present) < 3 or len(pairs) == 0:
        return float("nan")
    y = mean[present]
    index = np.full(len(n), -1)
    index[present] = np.arange(len(present))
    i, j = index[pairs[:, 0]], index[pairs[:, 1]]
    dev = y - y.mean(axis=0)
    num = 2.0 * (dev[i] * dev[j]).sum(axis=0)                # symmetric weights, both directions
    den = (dev ** 2).sum(axis=0)
    w = 2.0 * len(pairs)
    values = len(present) / w * num / np.where(den > 0, den, np.nan)
    return float(np.nanmean(values))


def global_score(table: pd.DataFrame, by: Sequence[str] = ("image",),
                 variance: str = "weighted_variance", moran: str = "morans_i") -> pd.Series:
    """Johnson & Xie (2011) Global Score, normalised within each group of `by` (lower = better)."""
    def norm(col: pd.Series) -> pd.Series:
        lo, hi = col.min(), col.max()
        return (col - lo) / (hi - lo) if hi > lo else col * 0.0

    g = table.groupby(list(by), group_keys=False)
    return g[variance].transform(norm) + g[moran].transform(norm)


# ── boundaries ────────────────────────────────────────────────────────────────

def _internal_boundaries(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(pixels on a boundary between two segments, pixels touching the background)."""
    internal = np.zeros(labels.shape, bool)
    touches_bg = np.zeros(labels.shape, bool)
    for a, b, sa, sb in ((labels[:, :-1], labels[:, 1:], np.s_[:, :-1], np.s_[:, 1:]),
                         (labels[:-1, :], labels[1:, :], np.s_[:-1, :], np.s_[1:, :])):
        diff = (a != b) & (a > 0) & (b > 0)
        internal[sa] |= diff
        internal[sb] |= diff
        bg = (a == 0) != (b == 0)
        touches_bg[sa] |= bg & (a > 0)
        touches_bg[sb] |= bg & (b > 0)
    return internal, touches_bg


def boundary_contrast(lightness: np.ndarray, labels: np.ndarray, sigma: float = 1.0) -> float:
    """Mean gradient magnitude of the smoothed lightness on internal boundaries divided by its
    mean on segment interiors (pixels touching the background are excluded from both)."""
    mask = labels > 0
    L = smooth_within(lightness, mask, sigma)
    grad = np.hypot(ndi.sobel(L, 0), ndi.sobel(L, 1))
    internal, touches_bg = _internal_boundaries(labels)
    near_bg = ndi.binary_dilation(touches_bg, iterations=2) | ~ndi.binary_erosion(mask, iterations=2)
    on_b = internal & ~near_bg
    inside = mask & ~ndi.binary_dilation(internal, iterations=1) & ~near_bg
    if not on_b.any() or not inside.any():
        return float("nan")
    return float(grad[on_b].mean() / max(grad[inside].mean(), 1e-12))


# ── partitions ────────────────────────────────────────────────────────────────

def variation_of_information(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """VI = H(A|B) + H(B|A) in bits over the pixels labelled in both (and in `mask`), and its
    normalisation by log2(number of pixels), in [0, 1]."""
    sel = (a > 0) & (b > 0)
    if mask is not None:
        sel &= mask
    x, y = a[sel].astype(np.int64), b[sel].astype(np.int64)
    if x.size == 0:
        return {"vi": float("nan"), "nvi": float("nan")}
    _, xi = np.unique(x, return_inverse=True)
    _, yi = np.unique(y, return_inverse=True)
    joint = np.bincount(xi * (yi.max() + 1) + yi).astype(np.float64)
    joint = joint[joint > 0] / x.size
    px = np.bincount(xi).astype(np.float64) / x.size
    py = np.bincount(yi).astype(np.float64) / x.size
    h = lambda p: float(-(p * np.log2(p)).sum())
    vi = 2 * h(joint) - h(px) - h(py)
    return {"vi": max(vi, 0.0), "nvi": max(vi, 0.0) / np.log2(x.size) if x.size > 1 else 0.0}


# ── masks ─────────────────────────────────────────────────────────────────────

def mask_metrics(mask: np.ndarray) -> dict:
    """Vegetated fraction and fragmentation of a binary mask (per megapixel of image)."""
    mpx = mask.size / 1e6
    comps, n_comp = ndi.label(mask, structure=_CROSS)
    bg, n_bg = ndi.label(~mask, structure=_CROSS)
    border = np.unique(np.concatenate([bg[0], bg[-1], bg[:, 0], bg[:, -1]]))
    n_holes = n_bg - int((border > 0).sum())
    edge = mask ^ ndi.binary_erosion(mask, structure=_CROSS)
    veg = int(mask.sum())
    return {
        "vegetation_fraction": round(float(mask.mean()), 4),
        "components_per_mpx": round(n_comp / mpx, 2),
        "holes_per_mpx": round(n_holes / mpx, 2),
        "edge_density": round(float(edge.sum() / veg), 4) if veg else float("nan"),
        "mean_component_area": round(veg / n_comp, 1) if n_comp else 0.0,
    }


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


# ── one call for a segmentation ───────────────────────────────────────────────

def segmentation_metrics(masked_rgb: np.ndarray, labels: np.ndarray,
                         ndvi: np.ndarray | None = None, shape: bool = True) -> dict:
    """Every reference-free measure of one segmentation, on fixed reference spaces: CIELAB of the
    masked RGB (L* weight 1) and, when given, the NDVI. Fixed spaces make the numbers comparable
    across SLIC inputs and fusion methods."""
    lab = lab_features(masked_rgb, 1.0)
    areas = np.bincount(labels.ravel())[1:]
    areas = areas[areas > 0]
    out = {
        "n_segments": int(areas.size),
        "area_median": float(np.median(areas)) if areas.size else 0.0,
        "area_p90": float(np.percentile(areas, 90)) if areas.size else 0.0,
        "area_max": int(areas.max()) if areas.size else 0,
        "ev_lab": explained_variation(lab, labels),
        "weighted_variance": weighted_variance(lab, labels),
        "morans_i": morans_i(lab, labels),
        "local_variance": mean_segment_std(lab, labels),
        "boundary_contrast": boundary_contrast(lab[..., 0], labels),
    }
    if ndvi is not None:
        out["ev_ndvi"] = explained_variation(ndvi, labels)
    if shape:
        from .segments import segment_table, summary_indicators

        table = segment_table(labels)
        ind = summary_indicators(table)
        out |= {k: ind[k] for k in ("solidity_weighted", "pct_area_irregular") if k in ind}
    return out
