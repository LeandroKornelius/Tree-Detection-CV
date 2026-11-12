"""
Detection and pixel metrics of the external evaluation.

    TP        matched pair (Hungarian, 1:1) with IoU > threshold
    FP / FN   segment / reference without such a pair
    precision TP / (TP + FP)
    recall    TP / (TP + FN)
    F1        harmonic mean of precision and recall
"""

from __future__ import annotations

import numpy as np

from ..config import EVAL_COVERAGE_FRAC
from ..types.detection_scores import DetectionScores
from ..types.overlap_matrix import OverlapMatrix
from .matching import hungarian_match


def f1_score(precision: float, recall: float) -> float:
    """F1 of a precision and a recall; NaN when either is undefined."""
    if np.isnan(precision) or np.isnan(recall):
        return float("nan")
    total = precision + recall
    return float(2 * precision * recall / total) if total > 0 else 0.0


def _ratio(numerator: float, denominator: float) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def coverage_fractions(
    overlap: OverlapMatrix, coverage_frac: float = EVAL_COVERAGE_FRAC
) -> tuple[float, float]:
    """
    (over, under). A reference is over-segmented when more than one segment has over
    `coverage_frac` of its own area inside the reference; a segment is under-segmented when it
    holds over `coverage_frac` of the area of more than one reference.
    """
    n_references, n_segments = overlap.intersection.shape
    if n_references == 0 or n_segments == 0:
        return (
            0.0 if n_references else float("nan"),
            0.0 if n_segments else float("nan"),
        )
    segment_share = overlap.intersection / overlap.segment_areas[None, :]
    reference_share = overlap.intersection / overlap.reference_areas[:, None]
    over = (segment_share > coverage_frac).sum(axis=1) > 1
    under = (reference_share > coverage_frac).sum(axis=0) > 1
    return float(over.mean()), float(under.mean())


def detection_scores(
    overlap: OverlapMatrix,
    iou_threshold: float,
    coverage_frac: float = EVAL_COVERAGE_FRAC,
) -> DetectionScores:
    """Metrics of one image at one IoU threshold."""
    iou = overlap.iou
    n_references, n_predictions = iou.shape
    rows, cols = hungarian_match(iou)
    matched = iou[rows, cols]
    hits = matched[matched > iou_threshold]

    tp = int(hits.size)
    precision = _ratio(tp, n_predictions)
    recall = _ratio(tp, n_references)
    over, under = coverage_fractions(overlap, coverage_frac)
    return DetectionScores(
        n_predictions=n_predictions,
        n_references=n_references,
        tp=tp,
        fp=n_predictions - tp,
        fn=n_references - tp,
        precision=precision,
        recall=recall,
        f1=f1_score(precision, recall),
        mean_iou=float(hits.mean()) if tp else float("nan"),
        prediction_reference_ratio=_ratio(n_predictions, n_references),
        over_segmented_fraction=over,
        under_segmented_fraction=under,
    )


def best_iou_per_reference(overlap: OverlapMatrix) -> np.ndarray:
    """Highest IoU of each reference with any segment, regardless of the 1:1 assignment."""
    iou = overlap.iou
    return iou.max(axis=1) if iou.shape[1] else np.zeros(iou.shape[0])


def matched_segment_ids(overlap: OverlapMatrix, iou_threshold: float) -> np.ndarray:
    """Labels of the segments in a true-positive pair at `iou_threshold`."""
    iou = overlap.iou
    rows, cols = hungarian_match(iou)
    return overlap.segment_ids[cols[iou[rows, cols] > iou_threshold]]


def pixel_counts(prediction: np.ndarray, reference: np.ndarray) -> dict[str, int]:
    """Foreground pixel counts of one image, to be summed for the global aggregation."""
    return {
        "pixel_tp": int((prediction & reference).sum()),
        "pixel_fp": int((prediction & ~reference).sum()),
        "pixel_fn": int((~prediction & reference).sum()),
    }


def pixel_scores(tp: int, fp: int, fn: int) -> dict[str, float]:
    """IoU and F1 of the foreground from (summed) pixel counts."""
    return {"iou": _ratio(tp, tp + fp + fn), "f1": _ratio(2 * tp, 2 * tp + fp + fn)}


def drop_ignored_segments(labels: np.ndarray, ignore_mask: np.ndarray, frac: float) -> np.ndarray:
    """Copy of `labels` without the segments having over `frac` of their area in `ignore_mask`."""
    total = np.bincount(labels.ravel())
    inside = np.bincount(labels[ignore_mask], minlength=total.size)
    lut = np.arange(total.size, dtype=labels.dtype)
    share = np.divide(inside, total, out=np.zeros(total.size), where=total > 0)
    lut[share > frac] = 0
    lut[0] = 0
    return lut[labels]
