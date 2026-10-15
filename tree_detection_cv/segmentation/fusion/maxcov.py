"""
MaxCov-merging: global superpixel merging via Set Maximum Coverage.

Reference: Yang, X., Zhang, Z., Zhang, L., Fan, X., Ye, Q., Fu, L. (2024). Global
superpixel-merging via set maximum coverage. Engineering Applications of Artificial Intelligence,
127, 107212. https://doi.org/10.1016/j.engappai.2023.107212
Authors' code (MATLAB/C++): https://github.com/xbyang1000/Region-merging

Algorithm 1 (one tolerance eps):
    * Bottom-up virtual merging (Eq. 9, as in RegionMerge.cpp): a region S of layer l gains an
      adjacent unit u when the colour of u is closer than eps to some member of S that is
      adjacent to u. Layers are built until an empty one appears.
    * Up-bottom real merging: from the top layer down, select disjoint regions with the
      "longest-and-shortest" strategy (the disjoint pair with the largest colour distance first,
      then, by increasing distance to the selected ones, every element disjoint from all of
      them) and drop from the lower layers every element intersecting a selected one.
Algorithm 2 (asymptotic): Algorithm 1 for eps = step, 2*step, ..., eps_max; after each round the
merged regions become the new units (mean colour recomputed). The authors' demo runs 1..150.

Colour = mean RGB in 0-255, Euclidean distance, as in the paper.

Declared differences from the authors' implementation:
    * the background (label 0) is not a unit;
    * the longest-and-shortest selection checks disjointness against ALL selected elements (as
      written in the paper); the MATLAB code checks only against the nearest one;
    * `max_layer_size` caps the combinatorial growth of a layer; truncated rounds are counted;
    * the redundant-region preprocessing (Eq. 10) is not applied: the paper gives no threshold
      for it and the authors' public code does not apply it either;
    * `max_area` is an optional addition (None = faithful).
"""

from __future__ import annotations

import numpy as np

from ._regions import adjacency_dict, as_unit_rgb, region_sums, sequential


def _virtual_layers(units, adj, color, tol, max_layer_size):
    layers = [[frozenset([u]) for u in units]]
    current = layers[0]
    truncated = False
    while True:
        nxt = set()
        for region in current:
            frontier = set().union(*(adj.get(m, ()) for m in region)) - region
            for u in frontier:
                nbrs_u = adj.get(u, ())
                if any(m in nbrs_u and np.linalg.norm(color[u] - color[m]) < tol for m in region):
                    nxt.add(region | {u})
        if not nxt:
            break
        if len(nxt) > max_layer_size:
            truncated = True
            break
        current = sorted(nxt, key=lambda r: tuple(sorted(r)))
        layers.append(current)
    return layers, truncated


def _longest_and_shortest(candidates, color):
    if len(candidates) == 1:
        return [candidates[0]]
    means = np.array([np.mean([color[u] for u in c], axis=0) for c in candidates])
    dist = np.linalg.norm(means[:, None, :] - means[None, :, :], axis=-1)
    k = len(candidates)
    disjoint = np.array(
        [[i != j and not (candidates[i] & candidates[j]) for j in range(k)] for i in range(k)]
    )
    if not disjoint.any():
        return [candidates[0]]
    i, j = np.unravel_index(np.argmax(np.where(disjoint, dist, -1.0)), dist.shape)
    chosen = [i, j]
    used = set(candidates[i]) | set(candidates[j])
    rest = [r for r in range(k) if r not in (i, j)]
    while rest:
        r = min(rest, key=lambda x: dist[chosen, x].min())
        rest.remove(r)
        if not (candidates[r] & used):
            chosen.append(r)
            used |= candidates[r]
    return [candidates[c] for c in chosen]


def merge_maxcov(
    rgb: np.ndarray,
    labels: np.ndarray,
    eps_max: float = 40.0,
    eps_step: float = 1.0,
    max_layer_size: int = 20_000,
    max_area: int | None = None,
) -> tuple[np.ndarray, dict]:
    rgb255 = as_unit_rgb(rgb) * 255.0
    current = labels.astype(np.int64).copy()
    truncated_rounds = 0
    rounds_with_merges = 0

    for tol in np.arange(eps_step, eps_max + 1e-9, eps_step):
        units = np.unique(current[current > 0]).tolist()
        if len(units) < 2:
            break
        n, s, _ = region_sums(rgb255, current)
        color = {u: s[u] / n[u] for u in units}
        adj = adjacency_dict(current)

        layers, truncated = _virtual_layers(units, adj, color, tol, max_layer_size)
        truncated_rounds += int(truncated)
        if len(layers) < 2:
            continue

        selected, used = [], set()
        for layer in reversed(layers[1:]):
            candidates = [c for c in layer if not (c & used)]
            if max_area is not None:
                candidates = [c for c in candidates if sum(n[u] for u in c) <= max_area]
            if not candidates:
                continue
            for region in _longest_and_shortest(candidates, color):
                selected.append(region)
                used |= region
        if not selected:
            continue

        lut = np.arange(int(current.max()) + 1)
        for region in selected:
            target = min(region)
            for u in region:
                lut[u] = target
        current = lut[current]
        rounds_with_merges += 1

    info = {"truncated_rounds": truncated_rounds, "rounds_with_merges": rounds_with_merges}
    return sequential(current), info
