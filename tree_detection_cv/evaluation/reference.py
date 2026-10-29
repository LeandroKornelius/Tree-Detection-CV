"""
Evaluation of a segmentation against reference crown masks (one integer per crown,
0 = background), e.g. the delineated crowns of a public benchmark: pixel IoU.

Matching is one-to-one (Hungarian assignment on IoU) and a match counts when IoU >= iou_min.
`labels` is normally already filtered by an area protocol (segments outside it set to 0).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def _match(iou: np.ndarray, iou_min: float) -> tuple[int, np.ndarray]:
    """Number of one-to-one matches with IoU >= iou_min and the IoU of those matches."""
    if iou.size == 0:
        return 0, np.empty(0)
    rows, cols = linear_sum_assignment(-iou)
    matched = iou[rows, cols]
    matched = matched[matched >= iou_min]
    return int(matched.size), matched


def _scores(n_ref: int, n_pred: int, tp: int, matched: np.ndarray) -> dict:
    recall = tp / n_ref if n_ref else 0.0
    precision = tp / n_pred if n_pred else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n_reference": n_ref,
        "n_segments": n_pred,
        "true_positives": tp,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mean_matched_iou": round(float(matched.mean()), 4) if matched.size else 0.0,
    }


def evaluate_against_masks(
    labels: np.ndarray, reference: np.ndarray, iou_min: float = 0.5
) -> dict:
    """
    Pixel-level comparison with reference instance masks.

    Besides precision / recall / F1 and the mean IoU of matched pairs:
        best_iou_mean     mean over reference crowns of their best IoU with any segment
        over_segmentation mean number of segments lying mostly (> 50%) inside one crown
        under_segmentation share of segments covering > 20% of two or more crowns
    """
    ref = reference.astype(np.int64)
    pred = labels.astype(np.int64)
    k, m = int(ref.max()) + 1, int(pred.max()) + 1
    inter = np.bincount(ref.ravel() * m + pred.ravel(), minlength=k * m).reshape(k, m)[1:, 1:]
    area_ref = np.bincount(ref.ravel(), minlength=k)[1:].astype(float)
    area_pred = np.bincount(pred.ravel(), minlength=m)[1:].astype(float)
    ref_ok, pred_ok = area_ref > 0, area_pred > 0
    inter, area_ref, area_pred = inter[ref_ok][:, pred_ok], area_ref[ref_ok], area_pred[pred_ok]

    n_ref, n_pred = len(area_ref), len(area_pred)
    if n_ref == 0 or n_pred == 0:
        return _scores(n_ref, n_pred, 0, np.empty(0)) | {
            "best_iou_mean": 0.0,
            "over_segmentation": np.nan,
            "under_segmentation": np.nan,
        }
    iou = inter / (area_ref[:, None] + area_pred[None, :] - inter)
    tp, matched = _match(iou, iou_min)
    inside = inter / area_pred[None, :]  # share of each segment inside each crown
    covers = inter / area_ref[:, None]  # share of each crown covered by each segment
    return _scores(n_ref, n_pred, tp, matched) | {
        "best_iou_mean": round(float(iou.max(axis=1).mean()), 4),
        "over_segmentation": round(float((inside > 0.5).sum(axis=1).mean()), 3),
        "under_segmentation": round(float(((covers > 0.2).sum(axis=0) >= 2).mean()), 4),
    }
