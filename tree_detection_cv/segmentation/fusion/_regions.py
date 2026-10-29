"""
Region statistics and adjacency shared by every fusion method.

Conventions used throughout the fusion package:
    * `labels` is an integer label image; 0 is background (outside the vegetation mask) and
      never takes part in any graph, so background pixels stay 0 in every output.
    * Statistics are kept as sums (count, sum, sum of squares per channel) so that the mean and
      the standard deviation of a union of regions are exact and O(1) to update.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import graph as skgraph
from skimage.color import rgb2lab
from skimage.morphology import convex_hull_image
from skimage.segmentation import relabel_sequential


def validate_inputs(rgb: np.ndarray, labels: np.ndarray) -> None:
    if rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError(f"rgb must be (H, W, 3), got {rgb.shape}")
    if labels.shape != rgb.shape[:2]:
        raise ValueError(f"labels {labels.shape} and rgb {rgb.shape[:2]} differ in size")
    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError(f"labels must be an integer array, got {labels.dtype}")
    if labels.min() < 0:
        raise ValueError("labels must be >= 0 (0 = background)")


def as_unit_rgb(rgb: np.ndarray) -> np.ndarray:
    """Float RGB in [0, 1]; uint8 or 0-255 floats are rescaled."""
    rgb = rgb.astype(np.float64)
    return rgb / 255.0 if rgb.max() > 1.0 else rgb


def lab_features(rgb: np.ndarray, lightness_weight: float = 1.0) -> np.ndarray:
    """CIELAB with L* multiplied by `lightness_weight`."""
    lab = rgb2lab(as_unit_rgb(rgb))
    lab[..., 0] *= lightness_weight
    return lab


def region_sums(features: np.ndarray, labels: np.ndarray):
    """
    Per-label pixel count, per-channel sum and per-channel sum of squares, indexed by label
    (index 0 holds the background and is never used).
    """
    flat = labels.ravel()
    size = int(labels.max()) + 1
    px = features.reshape(-1, features.shape[-1]).astype(np.float64)
    n = np.bincount(flat, minlength=size).astype(np.float64)
    s = np.stack([np.bincount(flat, px[:, c], minlength=size) for c in range(px.shape[1])], 1)
    s2 = np.stack(
        [np.bincount(flat, px[:, c] ** 2, minlength=size) for c in range(px.shape[1])], 1
    )
    return n, s, s2


def mean_std(n: float, s: np.ndarray, s2: np.ndarray) -> float:
    """Mean over channels of the per-channel std (same definition as px.std(axis=0).mean())."""
    var = np.maximum(s2 / n - (s / n) ** 2, 0.0)
    return float(np.sqrt(var).mean())


def adjacent_pairs(labels: np.ndarray) -> np.ndarray:
    """Unique (a, b) pairs, a < b, of 4-connected labels; background excluded. Shape (k, 2)."""
    pairs = []
    for a, b in ((labels[:, :-1], labels[:, 1:]), (labels[:-1, :], labels[1:, :])):
        sel = (a != b) & (a > 0) & (b > 0)
        pairs.append(np.stack([np.minimum(a[sel], b[sel]), np.maximum(a[sel], b[sel])], 1))
    stacked = np.concatenate(pairs) if pairs else np.empty((0, 2), dtype=labels.dtype)
    return np.unique(stacked, axis=0) if len(stacked) else stacked


def adjacency_dict(labels: np.ndarray) -> dict[int, set[int]]:
    adj: dict[int, set[int]] = {}
    for a, b in adjacent_pairs(labels).tolist():
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    return adj


def boundary_sums(labels: np.ndarray, values: np.ndarray) -> dict[tuple[int, int], list[float]]:
    """
    For every pair of adjacent labels, sum and count of `values` over the pixel pairs that
    straddle their shared boundary (each pixel pair contributes the mean of its two values).
    """
    size = int(labels.max()) + 1
    acc: dict[tuple[int, int], list[float]] = {}
    for a, b, va, vb in (
        (labels[:, :-1], labels[:, 1:], values[:, :-1], values[:, 1:]),
        (labels[:-1, :], labels[1:, :], values[:-1, :], values[1:, :]),
    ):
        sel = (a != b) & (a > 0) & (b > 0)
        lo = np.minimum(a[sel], b[sel]).astype(np.int64)
        hi = np.maximum(a[sel], b[sel]).astype(np.int64)
        key = lo * size + hi
        uniq, inv = np.unique(key, return_inverse=True)
        sums = np.bincount(inv, weights=(va[sel] + vb[sel]) / 2.0)
        counts = np.bincount(inv)
        for k, sm, ct in zip(uniq.tolist(), sums.tolist(), counts.tolist()):
            pair = (k // size, k % size)
            if pair in acc:
                acc[pair][0] += sm
                acc[pair][1] += ct
            else:
                acc[pair] = [sm, ct]
    return acc


def empty_rag(labels: np.ndarray) -> skgraph.RAG:
    """RAG with one node per foreground label (attribute `labels` = [label]) and no edges."""
    rag = skgraph.RAG()
    for v in np.unique(labels[labels > 0]).tolist():
        rag.add_node(v)
        rag.nodes[v]["labels"] = [v]
    return rag


def bounding_boxes(labels: np.ndarray) -> dict[int, tuple[int, int, int, int]]:
    """label -> (row0, row1, col0, col1), half-open."""
    out = {}
    for lbl, sl in enumerate(ndi.find_objects(labels), start=1):
        if sl is not None:
            out[lbl] = (sl[0].start, sl[0].stop, sl[1].start, sl[1].stop)
    return out


def union_box(a, b):
    return (min(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), max(a[3], b[3]))


def solidity_of(labels: np.ndarray, members: list[int], box) -> float:
    """Solidity (area / convex-hull area) of the union of `members`, computed inside `box`."""
    crop = np.isin(labels[box[0] : box[1], box[2] : box[3]], members)
    hull = convex_hull_image(crop)
    return float(crop.sum() / max(hull.sum(), 1))


def finalize(labels: np.ndarray, groups: dict[int, list[int]]) -> np.ndarray:
    """
    Builds the output label image from `groups` (any key -> list of input labels). Background
    stays 0; output labels are 1..len(groups), sequential.
    """
    lut = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    for new, members in enumerate(groups.values(), start=1):
        lut[np.asarray(members, dtype=np.int64)] = new
    return lut[labels]


def sequential(labels: np.ndarray) -> np.ndarray:
    return relabel_sequential(labels)[0].astype(np.int32)


def n_segments(labels: np.ndarray) -> int:
    return int(np.unique(labels[labels > 0]).size)

def smooth_within(values: np.ndarray, mask: np.ndarray, sigma: float) -> np.ndarray:
    """
    Gaussian smoothing of `values` using only the pixels inside `mask` (normalised convolution):
    background pixels do not darken the crowns' edges. Outside the mask the result is 0.
    sigma <= 0 returns `values` unchanged inside the mask.
    """
    if sigma <= 0:
        return np.where(mask, values, 0.0)
    num = ndi.gaussian_filter(np.where(mask, values, 0.0), sigma)
    den = ndi.gaussian_filter(mask.astype(float), sigma)
    return np.where(mask, num / np.maximum(den, 1e-12), 0.0)