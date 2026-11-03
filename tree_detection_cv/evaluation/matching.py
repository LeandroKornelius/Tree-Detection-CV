"""
Segment <-> ground-truth correspondence.

Only pairs that actually overlap are computed (never the full N x M matrix).
Every later metric (delineation, flag metrics) starts from `overlap_pairs`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ..types.ground_truth import GroundTruth

PAIR_COLUMNS = (
    "label", "gt_id", "inter", "seg_area", "gt_area",
    "mask_iou", "iou", "frac_gt_in_seg", "frac_seg_in_gt",
)


def _box_iou(a, b) -> float:
    r0, c0 = max(a[0], b[0]), max(a[1], b[1])
    r1, c1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, r1 - r0) * max(0, c1 - c0)
    area = lambda x: (x[2] - x[0]) * (x[3] - x[1])  # noqa: E731
    return inter / (area(a) + area(b) - inter)


def overlap_pairs(
    labels: np.ndarray, gt: GroundTruth, bbox_iou_for_boxes: bool = True
) -> pd.DataFrame:
    """
    One row per (segment, GT crown) pair sharing at least one pixel.

    `mask_iou` is always pixel IoU. `iou` is the one used for matching: equal to
    `mask_iou` for polygon GT, and the segment-bbox vs GT-box IoU for box GT
    (NEON protocol) when `bbox_iou_for_boxes`, since a box always contains
    background and would bias the pixel IoU downward.
    """
    labels = np.asarray(labels)
    if labels.shape != tuple(gt.image_shape):
        raise ValueError(f"labels {labels.shape} != GT image {gt.image_shape}")
    seg_areas = np.bincount(labels.ravel())
    slices = ndi.find_objects(labels)

    rows = []
    for gt_id, crown in enumerate(gt.crowns):
        r0, c0, r1, c1 = crown.bbox
        ids, inter = np.unique(labels[r0:r1, c0:c1][crown.mask], return_counts=True)
        gt_area = crown.area
        for lab, n in zip(ids, inter):
            if lab == 0:
                continue
            seg_area = int(seg_areas[lab])
            mask_iou = n / (gt_area + seg_area - n)
            iou = mask_iou
            if crown.is_box and bbox_iou_for_boxes:
                sl = slices[lab - 1]
                iou = _box_iou((sl[0].start, sl[1].start, sl[0].stop, sl[1].stop), crown.bbox)
            rows.append((int(lab), gt_id, int(n), seg_area, gt_area, mask_iou, iou,
                         n / gt_area, n / seg_area))
    return pd.DataFrame(rows, columns=list(PAIR_COLUMNS))


def match_one_to_one(pairs: pd.DataFrame, iou_thr: float = 0.5) -> pd.DataFrame:
    """
    Greedy matching by decreasing IoU, keeping pairs with IoU > iou_thr.
    With disjoint segments and disjoint GT, IoU > 0.5 is already one-to-one; the
    greedy step only matters when GT boxes overlap (NEON).
    """
    cand = pairs[pairs["iou"] > iou_thr].sort_values("iou", ascending=False)
    used_seg, used_gt, keep = set(), set(), []
    for idx, lab, g in zip(cand.index, cand["label"], cand["gt_id"]):
        if lab not in used_seg and g not in used_gt:
            used_seg.add(lab), used_gt.add(g), keep.append(idx)
    return cand.loc[keep].reset_index(drop=True)


def _segment_ids(labels: np.ndarray) -> pd.Index:
    ids = np.unique(labels)
    return pd.Index(ids[ids > 0], name="label")


def count_contained_gt(
    labels: np.ndarray, gt: GroundTruth, pairs: pd.DataFrame, frac: float = 0.5
) -> pd.Series:
    """
    N_S per segment label (0 for segments containing no GT crown).

    Polygon crown: counted in S when more than `frac` of its area lies in S.
    Box crown: counted in S when the box centre falls in S (box area is unreliable).
    N_S >= 2 means the segment is a real fusion (under-segmentation).
    """
    labels = np.asarray(labels)
    counts = pd.Series(0, index=_segment_ids(labels), dtype=int, name="n_contained")

    is_box = np.array([c.is_box for c in gt.crowns], dtype=bool)
    if len(pairs):
        poly_pairs = pairs[~is_box[pairs["gt_id"].to_numpy()]]
        hit = poly_pairs.loc[poly_pairs["frac_gt_in_seg"] > frac, "label"].value_counts()
        counts = counts.add(hit, fill_value=0).astype(int)
    for crown in (c for c in gt.crowns if c.is_box):
        lab = int(labels[crown.center])
        if lab > 0:
            counts.loc[lab] += 1
    return counts


def excluded_segments(labels: np.ndarray, gt: GroundTruth, frac: float = 0.5) -> pd.Series:
    """True for segments with more than `frac` of their area inside `gt.ignore_mask`."""
    labels = np.asarray(labels)
    index = _segment_ids(labels)
    if gt.ignore_mask is None:
        return pd.Series(False, index=index, name="excluded")
    total = np.bincount(labels.ravel())
    inside = np.bincount(labels[gt.ignore_mask], minlength=total.size)
    ids = index.to_numpy()
    return pd.Series(inside[ids] / total[ids] > frac, index=index, name="excluded")
