"""
Persistence (dynamics) merging on the region adjacency graph.

Each region gets the mean of the smoothed lightness L* of its pixels; each pair of adjacent
regions gets a "pass" value, the mean smoothed L* along their shared boundary. Edges are processed
from the brightest pass to the darkest; every component is represented by its brightest region
(its peak). When an edge joins two components, they stay separate only if BOTH peaks rise at
least `persistence` L* above the pass, i.e. the valley between them is deep relative to both
crowns. Otherwise the lower component is absorbed into the higher one (elder rule).

This is the watershed hierarchy by dynamics (Najman & Schmitt, 1996, IEEE TPAMI 18(12)) /
ToMATo persistence clustering (Chazal et al., 2013, J. ACM 60(6)) applied to superpixels.

Difference from BOUNDARY: BOUNDARY orders merges by valley = min(L_A, L_B) - L_boundary, which is
negative for any two regions of different brightness, so brightness steps are merged FIRST and
the order of merges depends on how the scene is cut into superpixels. Persistence orders by the
pass value and decides with the peaks of whole components, so the decision for a pair does not
depend on the order in which its neighbours were merged. Whether that makes a difference on
canopy imagery is what experiment E0 measures; it is not assumed here.

A brightness STEP without a darker strip is still merged unless `color_threshold` vetoes it:
without a valley there is no lightness evidence of two crowns.
"""

from __future__ import annotations

import numpy as np

from ._regions import boundary_sums, finalize, lab_features, region_sums, smooth_within


def merge_persistence(
    rgb: np.ndarray,
    labels: np.ndarray,
    persistence: float = 4.0,
    valley_sigma: float = 3.0,
    color_threshold: float | None = None,
    lightness_weight: float = 0.5,
    max_area: int | None = 250_000,
) -> np.ndarray:
    lab = lab_features(rgb, lightness_weight=1.0)
    smoothed_l = smooth_within(lab[..., 0], labels > 0, valley_sigma)
    lab[..., 0] *= lightness_weight

    size = int(labels.max()) + 1
    n, s, _ = region_sums(lab, labels)
    brightness = np.bincount(labels.ravel(), weights=smoothed_l.ravel(), minlength=size)
    brightness = brightness / np.maximum(n, 1)

    passes = sorted(((bs / bc, a, b) for (a, b), (bs, bc) in boundary_sums(labels, smoothed_l).items()),
                    key=lambda e: (-e[0], e[1], e[2]))       # brightest pass first, ties by label

    parent = np.arange(size)
    peak = brightness.copy()
    area = n.copy()
    colour = s.copy()

    def find(x: int) -> int:
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:                              # path compression
            parent[x], x = root, parent[x]
        return root

    for value, a, b in passes:
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if peak[ra] - value >= persistence and peak[rb] - value >= persistence:
            continue                                          # deep valley for both: real limit
        if max_area is not None and area[ra] + area[rb] > max_area:
            continue
        if color_threshold is not None and np.linalg.norm(
            colour[ra] / area[ra] - colour[rb] / area[rb]
        ) >= color_threshold:
            continue
        hi, lo = (ra, rb) if (peak[ra], -ra) >= (peak[rb], -rb) else (rb, ra)
        parent[lo] = hi
        area[hi] += area[lo]
        colour[hi] += colour[lo]

    groups: dict[int, list[int]] = {}
    for v in np.unique(labels[labels > 0]).tolist():
        groups.setdefault(find(v), []).append(v)
    return finalize(labels, groups)
