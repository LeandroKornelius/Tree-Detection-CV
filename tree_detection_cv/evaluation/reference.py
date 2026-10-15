"""
Evaluation of a segmentation against reference annotations.

Two kinds of reference are supported:
    * instance masks (one integer per crown, 0 = background): pixel IoU;
    * bounding boxes (e.g. the YOLO labels of the dataset): box IoU between each reference box
      and the bounding box of each segment. Crowns are irregular, so box IoU is an approximation
      of crown overlap; it is meant to compare methods under the same rule, not as an absolute
      accuracy.

Matching is one-to-one (Hungarian assignment on IoU) and a match counts when IoU >= iou_min.
`labels` is normally already filtered by an area protocol (segments outside it set to 0).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage.measure import regionprops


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


# ── Instance masks ────────────────────────────────────────────────────────────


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


# ── Bounding boxes (YOLO) ─────────────────────────────────────────────────────


def load_yolo_boxes(
    path: Path, height: int, width: int, classes: set[int] | None = None
) -> np.ndarray:
    """
    Reads a YOLO label file (`class cx cy w h`, normalised to [0, 1]) and returns pixel boxes
    (row0, col0, row1, col1) as floats, shape (n, 4). `classes` filters by class id.
    """
    boxes = []
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls, cx, cy, w, h = int(float(parts[0])), *map(float, parts[1:5])
        if classes is not None and cls not in classes:
            continue
        boxes.append(
            [
                (cy - h / 2) * height,
                (cx - w / 2) * width,
                (cy + h / 2) * height,
                (cx + w / 2) * width,
            ]
        )
    return np.asarray(boxes, dtype=float).reshape(-1, 4)


def segment_boxes(labels: np.ndarray) -> np.ndarray:
    """Bounding boxes (row0, col0, row1, col1) of every segment, in regionprops order."""
    return np.asarray([p.bbox for p in regionprops(labels)], dtype=float).reshape(-1, 4)


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between boxes a (n, 4) and b (m, 4), format (row0, col0, row1, col1)."""
    r0 = np.maximum(a[:, None, 0], b[None, :, 0])
    c0 = np.maximum(a[:, None, 1], b[None, :, 1])
    r1 = np.minimum(a[:, None, 2], b[None, :, 2])
    c1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(r1 - r0, 0, None) * np.clip(c1 - c0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter)


def evaluate_against_boxes(labels: np.ndarray, boxes: np.ndarray, iou_min: float = 0.5) -> dict:
    """
    Box-level comparison with reference boxes.

    Besides precision / recall / F1 and the mean box IoU of matched pairs:
        segments_per_box   mean number of segments whose centroid lies inside each box
                           (over-segmentation: ideal ~1)
        boxes_per_segment  share of segments whose box contains the centres of >= 2 reference
                           boxes (under-segmentation: ideal ~0)
    """
    props = regionprops(labels)
    pred = segment_boxes(labels)
    n_ref, n_pred = len(boxes), len(pred)
    if n_ref == 0 or n_pred == 0:
        return _scores(n_ref, n_pred, 0, np.empty(0)) | {
            "segments_per_box": np.nan,
            "boxes_per_segment": np.nan,
        }
    tp, matched = _match(box_iou(boxes, pred), iou_min)

    cent = np.asarray([p.centroid for p in props])
    in_box = (
        (cent[None, :, 0] >= boxes[:, None, 0])
        & (cent[None, :, 0] < boxes[:, None, 2])
        & (cent[None, :, 1] >= boxes[:, None, 1])
        & (cent[None, :, 1] < boxes[:, None, 3])
    )
    centres = np.stack([(boxes[:, 0] + boxes[:, 2]) / 2, (boxes[:, 1] + boxes[:, 3]) / 2], 1)
    holds = (
        (centres[None, :, 0] >= pred[:, None, 0])
        & (centres[None, :, 0] < pred[:, None, 2])
        & (centres[None, :, 1] >= pred[:, None, 1])
        & (centres[None, :, 1] < pred[:, None, 3])
    )
    return _scores(n_ref, n_pred, tp, matched) | {
        "segments_per_box": round(float(in_box.sum(axis=1).mean()), 3),
        "boxes_per_segment": round(float((holds.sum(axis=1) >= 2).mean()), 4),
    }
