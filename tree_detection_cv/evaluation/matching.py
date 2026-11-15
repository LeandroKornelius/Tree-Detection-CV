"""
One-to-one matching between ground truth and predictions.

The Hungarian algorithm maximizes the total IoU over the full IoU matrix (no threshold applied
beforehand, as in the NeonTreeEvaluation benchmark); the IoU threshold then decides which of
the assigned pairs are valid.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

from ..types.ground_truth import GTCrown


def hungarian_pairs(iou: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(gt positions, prediction positions, IoU) of the assigned pairs with IoU > 0."""
    if iou.size == 0:
        empty = np.zeros(0, dtype=np.intp)
        return empty, empty, np.zeros(0, dtype=float)
    rows, cols = linear_sum_assignment(iou, maximize=True)
    values = iou[rows, cols]
    keep = values > 0
    return rows[keep], cols[keep], values[keep]


def preds_per_gt(iou: np.ndarray) -> float:
    """Mean, over the GTs, of the number of predictions with IoU > 0; NaN without GT."""
    return float((iou > 0).sum(axis=1).mean()) if iou.shape[0] else float("nan")


# Boxes (NEON)


def label_boxes(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    (ids, boxes, segment areas) of a label image. Boxes are the axis-aligned envelopes as
    (xmin, ymin, xmax, ymax) in the pixel coordinates of the annotations: a pixel is a unit
    cell, so the envelope of columns c0..c1 spans [c0, c1 + 1].
    """
    labels = np.asarray(labels)
    areas = np.bincount(labels.ravel())
    ids, boxes = [], []
    for position, slices in enumerate(ndi.find_objects(labels)):
        if slices is None:
            continue
        rows, cols = slices
        ids.append(position + 1)
        boxes.append((cols.start, rows.start, cols.stop, rows.stop))
    ids = np.asarray(ids, dtype=np.intp)
    return ids, np.asarray(boxes, dtype=float).reshape(-1, 4), areas[ids].astype(float)


def box_areas(boxes: np.ndarray) -> np.ndarray:
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])


def box_iou(gt_boxes: np.ndarray, pred_boxes: np.ndarray) -> np.ndarray:
    """IoU matrix (n_gt, n_pred) between two sets of (xmin, ymin, xmax, ymax) boxes."""
    gt, pred = gt_boxes[:, None, :], pred_boxes[None, :, :]
    width = np.clip(np.minimum(gt[..., 2], pred[..., 2]) - np.maximum(gt[..., 0], pred[..., 0]), 0, None)
    height = np.clip(np.minimum(gt[..., 3], pred[..., 3]) - np.maximum(gt[..., 1], pred[..., 1]), 0, None)
    intersection = width * height
    union = box_areas(gt_boxes)[:, None] + box_areas(pred_boxes)[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


# Rasterized masks (OAM-TCD)


def label_areas(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(ids, areas in px) of the segments of a label image (0 = background)."""
    counts = np.bincount(np.asarray(labels).ravel())
    ids = np.flatnonzero(counts)
    ids = ids[ids > 0]
    return ids, counts[ids].astype(float)


def mask_iou(crowns: list[GTCrown], labels: np.ndarray, pred_ids: np.ndarray, pred_areas: np.ndarray) -> np.ndarray:
    """Pixel IoU matrix (n_gt, n_pred) between the GT crown masks and the segments of `labels`."""
    labels = np.asarray(labels)
    column = np.full(int(labels.max(initial=0)) + 1, -1, dtype=np.intp)
    column[pred_ids] = np.arange(pred_ids.size)
    intersection = np.zeros((len(crowns), pred_ids.size), dtype=float)
    for row, crown in enumerate(crowns):
        r0, c0, r1, c1 = crown.bbox
        inside = labels[r0:r1, c0:c1][crown.mask]
        ids, counts = np.unique(inside[inside > 0], return_counts=True)
        intersection[row, column[ids]] = counts
    gt_areas = np.asarray([crown.area for crown in crowns], dtype=float)
    union = gt_areas[:, None] + pred_areas[None, :] - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def fraction_inside(labels: np.ndarray, region: np.ndarray, pred_ids: np.ndarray, pred_areas: np.ndarray) -> np.ndarray:
    """Share of the area of each segment that lies inside the boolean `region`."""
    labels = np.asarray(labels)
    inside = np.bincount(labels[region], minlength=int(labels.max(initial=0)) + 1)
    return inside[pred_ids] / pred_areas
