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
from scipy.sparse import csr_matrix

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


_BLOCK = 128  # rows of the distance matrix held in memory at a time


def _distances_to(means: np.ndarray, rows) -> np.ndarray:
    """
    Colour distances from the candidates in `rows` to every candidate, shape (len(rows), k).
    Channel-by-channel sum of squares, the same arithmetic as np.linalg.norm(axis=-1) on the
    dense (k, k) matrix (so ties resolve identically), without its slow small-axis reduction.
    """
    sub = means[rows]
    acc = None
    for c in range(means.shape[1]):
        d = sub[:, c][:, None] - means[:, c][None, :]
        acc = d * d if acc is None else acc + d * d
    return np.sqrt(acc)


def _longest_and_shortest(candidates, color):
    """
    Longest-and-shortest selection (Algorithm 1), streamed: identical result to the dense
    O(k^2) formulation, but only (_BLOCK, k) distance rows exist at once.
    """
    k = len(candidates)
    if k == 1:
        return [candidates[0]]
    means = np.array([np.mean([color[u] for u in c], axis=0) for c in candidates])

    # Sparse candidate x unit incidence: two candidates intersect iff they share a unit.
    units = sorted(set().union(*candidates))
    col = {u: i for i, u in enumerate(units)}
    rows_idx = [i for i, c in enumerate(candidates) for _ in c]
    cols_idx = [col[u] for c in candidates for u in c]
    inc = csr_matrix((np.ones(len(rows_idx)), (rows_idx, cols_idx)), shape=(k, len(units)))

    # Longest: the disjoint pair with the largest distance (first in row-major order on ties).
    best, pair = -1.0, None
    for start in range(0, k, _BLOCK):
        rows = np.arange(start, min(start + _BLOCK, k))
        overlap = (inc[rows] @ inc.T).toarray() > 0
        overlap[np.arange(len(rows)), rows] = True  # i == j is never a pair
        block = np.where(overlap, -1.0, _distances_to(means, rows))
        flat = int(np.argmax(block))
        if block.flat[flat] > best:
            best = float(block.flat[flat])
            pair = (int(rows[flat // k]), int(flat % k))
    if pair is None:
        return [candidates[0]]

    # Shortest: by increasing distance to the chosen ones, keep every candidate disjoint from
    # all chosen so far (ties: lowest index, as min() over the remaining list).
    i, j = pair
    chosen = [i, j]
    used = set(candidates[i]) | set(candidates[j])
    remaining = np.ones(k, dtype=bool)
    remaining[[i, j]] = False
    nearest = _distances_to(means, [i, j]).min(axis=0)
    nearest[~remaining] = np.inf
    for _ in range(k - 2):
        r = int(np.argmin(nearest))  # removed candidates hold inf; ties -> lowest index
        remaining[r] = False
        nearest[r] = np.inf
        if not (candidates[r] & used):
            chosen.append(r)
            used |= candidates[r]
            np.minimum(nearest, _distances_to(means, [r])[0], out=nearest, where=remaining)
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
