
"""
RAG with a colour threshold.

Adjacent superpixels whose mean colours (CIELAB) are closer than the threshold are linked, and
each connected component becomes one segment. Linking is transitive, so gradual colour changes
can chain across several crowns.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ._regions import adjacent_pairs, lab_features, region_sums, sequential


def merge_rag_threshold(rgb: np.ndarray, labels: np.ndarray, color_threshold: float) -> np.ndarray:
    lab = lab_features(rgb)
    n, s, _ = region_sums(lab, labels)
    pairs = adjacent_pairs(labels)
    size = int(labels.max()) + 1
    if len(pairs) == 0:
        return sequential(labels)

    means = s / np.maximum(n, 1)[:, None]
    dist = np.linalg.norm(means[pairs[:, 0]] - means[pairs[:, 1]], axis=1)
    keep = pairs[dist < color_threshold]
    graph = coo_matrix((np.ones(len(keep)), (keep[:, 0], keep[:, 1])), shape=(size, size)).tocsr()
    _, component = connected_components(graph, directed=False)

    merged = component[labels] + 1
    merged[labels == 0] = 0
    return sequential(merged)
