"""
Delineation metrics of Tong & Zhang (2025), Section 2.4.

    accuracy        n / N                   (Eq. 4, correct = IoU > 0.5)
    P, R, F1        mean over matched pairs (Eq. 6), P = inter/seg, R = inter/ref
    over_segmented  reference crowns covering > half of >= 2 segments (Jing et al.)
    missed          reference crowns covering > half of no segment   (Jing et al.)
    r2, rrmse       predicted vs reference area of matched crowns   (Eqs. 7-8)
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from ..types.ground_truth import GroundTruth
from .matching import match_one_to_one, overlap_pairs


def delineation_metrics(
    labels: np.ndarray,
    gt: GroundTruth,
    pairs: pd.DataFrame | None = None,
    iou_thr: float = 0.5,
    exclude_labels: Iterable[int] = (),
) -> dict:
    """
    Returns a flat dict (one row of a results table). `pairs` can be passed to
    avoid recomputing `overlap_pairs`. `exclude_labels` (e.g. segments inside the
    ignore mask) are dropped before matching and counting.
    """
    if pairs is None:
        pairs = overlap_pairs(labels, gt)
    exclude = set(int(i) for i in exclude_labels)
    if exclude:
        pairs = pairs[~pairs["label"].isin(exclude)]
    matches = match_one_to_one(pairs, iou_thr)

    n_ref = len(gt)
    seg_ids = np.unique(labels)
    n_seg = int(np.sum((seg_ids > 0) & ~np.isin(seg_ids, list(exclude))))

    precision = matches["inter"] / matches["seg_area"]
    recall = matches["inter"] / matches["gt_area"]
    f1 = 2 * precision * recall / (precision + recall)

    covered = pairs[pairs["frac_seg_in_gt"] > 0.5].groupby("gt_id").size()
    covered = covered.reindex(range(n_ref), fill_value=0)

    r2 = rrmse = np.nan
    if len(matches) >= 2:
        true, pred = matches["gt_area"].to_numpy(float), matches["seg_area"].to_numpy(float)
        ss_tot = np.sum((true - true.mean()) ** 2)
        r2 = 1 - np.sum((pred - true) ** 2) / ss_tot if ss_tot > 0 else np.nan
        rrmse = np.sqrt(np.mean((pred - true) ** 2)) / true.mean()

    return {
        "n_reference": n_ref,
        "n_segments": n_seg,
        "n_correct": len(matches),
        "accuracy": len(matches) / n_ref if n_ref else np.nan,
        "precision": float(precision.mean()) if len(matches) else np.nan,
        "recall": float(recall.mean()) if len(matches) else np.nan,
        "f1": float(f1.mean()) if len(matches) else np.nan,
        "over_segmented": int((covered >= 2).sum()),
        "missed": int((covered == 0).sum()),
        "r2": float(r2),
        "rrmse": float(rrmse),
    }
