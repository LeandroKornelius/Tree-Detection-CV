"""
MaxCov merging (Yang et al., 2024, Global superpixel-merging via set maximum coverage,
Engineering Applications of Artificial Intelligence 127, 107212).

For each tolerance eps = step, 2*step, ..., eps_max:
    1. Build candidate regions layer by layer: a region grows by one neighbour whose mean RGB
       colour is closer than eps to an adjacent member.
    2. From the top layer down, keep disjoint candidates (longest-and-shortest selection).
    3. The kept regions become the units of the next round.

Differences from the authors' code: the background is ignored, disjointness is checked against
all selected regions, layers are capped at `max_layer_size`, and Eq. 10 is not applied.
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


_BLOCK = 128  # rows of the distance matrix computed at a time


def _distances_to(means: np.ndarray, rows) -> np.ndarray:
    """Colour distances from the candidates in `rows` to all candidates."""
    sub = means[rows]
    acc = None
    for c in range(means.shape[1]):
        d = sub[:, c][:, None] - means[:, c][None, :]
        acc = d * d if acc is None else acc + d * d
    return np.sqrt(acc)


def _longest_and_shortest(candidates, color):
    """Selects disjoint candidates: the farthest pair first, then the rest by distance."""
    k = len(candidates)
    if k == 1:
        return [candidates[0]]
    means = np.array([np.mean([color[u] for u in c], axis=0) for c in candidates])

    # Two candidates overlap when they share a unit.
    units = sorted(set().union(*candidates))
    col = {u: i for i, u in enumerate(units)}
    rows_idx = [i for i, c in enumerate(candidates) for _ in c]
    cols_idx = [col[u] for c in candidates for u in c]
    inc = csr_matrix((np.ones(len(rows_idx)), (rows_idx, cols_idx)), shape=(k, len(units)))

    # Longest: the disjoint pair with the largest colour distance.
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

    # Shortest: by increasing distance, keep each candidate that does not overlap the chosen.
    i, j = pair
    chosen = [i, j]
    used = set(candidates[i]) | set(candidates[j])
    remaining = np.ones(k, dtype=bool)
    remaining[[i, j]] = False
    nearest = _distances_to(means, [i, j]).min(axis=0)
    nearest[~remaining] = np.inf
    for _ in range(k - 2):
        r = int(np.argmin(nearest))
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
