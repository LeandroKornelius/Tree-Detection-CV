"""Segment <-> reference correspondence: pixel overlaps and 1:1 Hungarian assignment."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..types.ground_truth import GroundTruth
from ..types.overlap_matrix import OverlapMatrix


def overlap_matrix(labels: np.ndarray, gt: GroundTruth) -> OverlapMatrix:
    """Pixel intersection of every reference with every segment (label 0 is background)."""
    labels = np.asarray(labels)
    if labels.shape != tuple(gt.image_shape):
        raise ValueError(f"labels {labels.shape} != reference image {gt.image_shape}")

    segment_ids, segment_areas = np.unique(labels[labels > 0], return_counts=True)
    intersection = np.zeros((len(gt.crowns), segment_ids.size), dtype=np.int64)
    for row, crown in enumerate(gt.crowns):
        r0, c0, r1, c1 = crown.bbox
        ids, counts = np.unique(labels[r0:r1, c0:c1][crown.mask], return_counts=True)
        inside = ids > 0
        intersection[row, np.searchsorted(segment_ids, ids[inside])] = counts[inside]

    return OverlapMatrix(
        intersection=intersection,
        reference_areas=np.array([crown.area for crown in gt.crowns], dtype=np.int64),
        segment_areas=segment_areas,
        segment_ids=segment_ids,
    )


def hungarian_match(iou: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    1:1 assignment maximising the total IoU; returns (reference rows, segment columns).

    Done once, independently of the IoU threshold: a pair at or below a threshold is not
    reassigned, its segment becomes a FP and its reference a FN. Pairs without any overlap
    are dropped, as they are not correspondences.
    """
    if iou.size == 0:
        return np.empty(0, dtype=np.intp), np.empty(0, dtype=np.intp)
    rows, cols = linear_sum_assignment(iou, maximize=True)
    overlapping = iou[rows, cols] > 0
    return rows[overlapping], cols[overlapping]
