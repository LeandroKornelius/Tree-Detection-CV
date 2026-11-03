"""
Hierarchical merging with vetoes.

The most similar pair of neighbours (distance between mean CIELAB colours) is merged first and
the distances to its neighbours are recomputed, until the closest pair is `color_threshold`
apart. A merge is vetoed (weight = inf) if the union is too large, too heterogeneous or,
optionally, much less convex than its parts.
"""

from __future__ import annotations

import numpy as np
from skimage import graph as skgraph

from ._regions import (
    adjacent_pairs,
    bounding_boxes,
    empty_rag,
    finalize,
    lab_features,
    mean_std,
    region_sums,
    solidity_of,
    union_box,
)


def merge_constrained(
    rgb: np.ndarray,
    labels: np.ndarray,
    color_threshold: float,
    lightness_weight: float = 0.5,
    max_std: float | None = None,
    max_std_increase: float | None = 3.0,
    max_area: int | None = 250_000,
    solidity_min_area: int | None = None,
    solidity_max_drop: float = 0.05,
) -> np.ndarray:
    lab = lab_features(rgb, lightness_weight)
    n, s, s2 = region_sums(lab, labels)
    use_solidity = solidity_min_area is not None
    boxes = bounding_boxes(labels) if use_solidity else {}

    rag = empty_rag(labels)
    for v in rag.nodes:
        rag.nodes[v].update(n=n[v], s=s[v].copy(), s2=s2[v].copy(), members=[v])
        if use_solidity:
            rag.nodes[v].update(box=boxes[v], solidity=None)

    def solidity(node: dict) -> float:
        if node["solidity"] is None:
            node["solidity"] = solidity_of(labels, node["members"], node["box"])
        return node["solidity"]

    def weight(a: dict, b: dict) -> float:
        nn = a["n"] + b["n"]
        if max_area is not None and nn > max_area:
            return np.inf
        if max_std is not None or max_std_increase is not None:
            std_union = mean_std(nn, a["s"] + b["s"], a["s2"] + b["s2"])
            if max_std is not None and std_union > max_std:
                return np.inf
            if max_std_increase is not None:
                std_parts = max(
                    mean_std(a["n"], a["s"], a["s2"]), mean_std(b["n"], b["s"], b["s2"])
                )
                if std_union > std_parts + max_std_increase:
                    return np.inf
        if use_solidity and min(a["n"], b["n"]) >= solidity_min_area:
            union = solidity_of(labels, a["members"] + b["members"], union_box(a["box"], b["box"]))
            if union < min(solidity(a), solidity(b)) - solidity_max_drop:
                return np.inf
        return float(np.linalg.norm(a["s"] / a["n"] - b["s"] / b["n"]))

    for a, b in adjacent_pairs(labels).tolist():
        rag.add_edge(a, b, weight=weight(rag.nodes[a], rag.nodes[b]))

    def merge_func(graph, src, dst):
        # Add the statistics of src to dst before the nodes are merged.
        d, sr = graph.nodes[dst], graph.nodes[src]
        d["n"] = d["n"] + sr["n"]
        d["s"] = d["s"] + sr["s"]
        d["s2"] = d["s2"] + sr["s2"]
        d["members"] = d["members"] + sr["members"]
        if use_solidity:
            d["box"] = union_box(d["box"], sr["box"])
            d["solidity"] = None

    def weight_func(graph, src, dst, nbr):
        return {"weight": weight(graph.nodes[dst], graph.nodes[nbr])}

    skgraph.merge_hierarchical(
        labels,
        rag,
        thresh=color_threshold,
        rag_copy=False,
        in_place_merge=True,
        merge_func=merge_func,
        weight_func=weight_func,
    )
    return finalize(labels, {v: rag.nodes[v]["members"] for v in rag.nodes})
