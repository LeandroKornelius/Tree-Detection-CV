"""
Shadow-valley merging.

Neighbouring crowns are usually separated by a darker strip. On the smoothed L*,

    valley(A, B) = min(mean L* of A, mean L* of B) - mean L* along their boundary

and pairs are merged from the smallest valley up while it is below `valley_threshold`.
Colour distance and area are used only as vetoes.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import graph as skgraph

from ._regions import (
    boundary_sums,
    empty_rag,
    finalize,
    lab_features,
    mean_std,
    region_sums,
)


def merge_boundary(
    rgb: np.ndarray,
    labels: np.ndarray,
    valley_threshold: float = 2.0,
    valley_sigma: float = 3.0,
    color_threshold: float = 25.0,
    lightness_weight: float = 0.5,
    max_std_increase: float | None = None,
    max_area: int | None = 250_000,
) -> np.ndarray:
    lab = lab_features(rgb, lightness_weight=1.0)
    smoothed_l = (
        ndi.gaussian_filter(lab[..., 0], valley_sigma) if valley_sigma > 0 else lab[..., 0]
    )
    lab[..., 0] *= lightness_weight

    n, s, s2 = region_sums(lab, labels)
    l_sum = np.bincount(labels.ravel(), weights=smoothed_l.ravel(), minlength=len(n))
    borders = boundary_sums(labels, smoothed_l)

    rag = empty_rag(labels)
    for v in rag.nodes:
        rag.nodes[v].update(n=n[v], s=s[v].copy(), s2=s2[v].copy(), l_sum=l_sum[v], members=[v])

    def weight(a: dict, b: dict, b_sum: float, b_count: float) -> float:
        nn = a["n"] + b["n"]
        if max_area is not None and nn > max_area:
            return np.inf
        if np.linalg.norm(a["s"] / a["n"] - b["s"] / b["n"]) >= color_threshold:
            return np.inf
        if max_std_increase is not None:
            std_union = mean_std(nn, a["s"] + b["s"], a["s2"] + b["s2"])
            std_parts = max(mean_std(a["n"], a["s"], a["s2"]), mean_std(b["n"], b["s"], b["s2"]))
            if std_union > std_parts + max_std_increase:
                return np.inf
        return float(min(a["l_sum"] / a["n"], b["l_sum"] / b["n"]) - b_sum / b_count)

    for (a, b), (b_sum, b_count) in borders.items():
        rag.add_edge(
            a,
            b,
            b_sum=b_sum,
            b_count=b_count,
            weight=weight(rag.nodes[a], rag.nodes[b], b_sum, b_count),
        )

    def merge_func(graph, src, dst):
        d, sr = graph.nodes[dst], graph.nodes[src]
        for key in ("n", "s", "s2", "l_sum"):
            d[key] = d[key] + sr[key]
        d["members"] = d["members"] + sr["members"]

    def weight_func(graph, src, dst, nbr):
        # The boundary of the merged region with nbr is the sum of both boundaries.
        b_sum = b_count = 0.0
        for x in (src, dst):
            if graph.has_edge(x, nbr):
                b_sum += graph[x][nbr]["b_sum"]
                b_count += graph[x][nbr]["b_count"]
        w = weight(graph.nodes[dst], graph.nodes[nbr], b_sum, b_count)
        return {"b_sum": b_sum, "b_count": b_count, "weight": w}

    skgraph.merge_hierarchical(
        labels,
        rag,
        thresh=valley_threshold,
        rag_copy=False,
        in_place_merge=True,
        merge_func=merge_func,
        weight_func=weight_func,
    )
    return finalize(labels, {v: rag.nodes[v]["members"] for v in rag.nodes})
