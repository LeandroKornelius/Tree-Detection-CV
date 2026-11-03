"""
Constrained hierarchical merging.

The most similar adjacent pair (CIELAB mean-colour distance) is merged first, with a priority
queue (`skimage.graph.merge_hierarchical`) and the adjacency updated after every merge, so the
result does not depend on label order. Merging stops when the closest pair is at least
`color_threshold` apart. A candidate merge is vetoed (edge weight = inf) when the union:

    * exceeds `max_area` pixels;
    * has mean per-channel std above `max_std` (absolute, optional);
    * has std larger than the more heterogeneous part by more than `max_std_increase`;
    * optionally, loses convexity: when both parts are at least `solidity_min_area` pixels and
      the solidity of the union is below the smaller solidity of the parts minus
      `solidity_max_drop`.

Statistics are exact running sums, so the std of a union never has to be re-read from pixels.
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
        # Called before RAG.merge_nodes: fold src into dst, so weight_func sees the union.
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
