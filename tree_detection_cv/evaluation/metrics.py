"""
Detection metrics from the matches of each image.

Undefined ratios are NaN and left out of the per-image means (the count of images that enter
each mean is reported): precision without TP + FP, recall without GT. F1 is computed as
2TP / (2TP + FP + FN), so it is 0 whenever there is something to find or something predicted
and no TP, and NaN only when the image has neither GT nor counted predictions.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

from ..types.image_match import ImageMatch

TP, FP, FN, IGNORED = "TP", "FP", "FN", "IGNORED"
METRICS = ("precision", "recall", "f1")


def prf(tp: float, fp: float, fn: float) -> dict[str, float]:
    nan = float("nan")
    return {
        "precision": tp / (tp + fp) if tp + fp > 0 else nan,
        "recall": tp / (tp + fn) if tp + fn > 0 else nan,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn > 0 else nan,
    }


def classify(match: ImageMatch, iou_threshold: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    (GT status, prediction status, valid pairs). Paired GT = TP, unpaired GT = FN; paired
    prediction = TP, unpaired ignorable prediction = IGNORED, any other unpaired one = FP.
    """
    valid = match.pair_iou >= iou_threshold
    gt_status = np.full(match.gt_ids.size, FN, dtype=object)
    gt_status[match.pair_gt[valid]] = TP
    pred_status = np.where(match.pred_ignorable, IGNORED, FP).astype(object)
    pred_status[match.pair_pred[valid]] = TP
    return gt_status, pred_status, valid


def image_row(match: ImageMatch, iou_threshold: float) -> dict:
    gt_status, pred_status, valid = classify(match, iou_threshold)
    tp, fn = int((gt_status == TP).sum()), int((gt_status == FN).sum())
    fp, ignored = int((pred_status == FP).sum()), int((pred_status == IGNORED).sum())
    return {
        "image_id": match.image_id,
        "grupo": match.group,
        "n_gt": int(match.gt_ids.size),
        "n_pred": int(match.pred_ids.size),
        "n_ignored": ignored,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        **prf(tp, fp, fn),
        "iou_medio_TP": float(match.pair_iou[valid].mean()) if valid.any() else float("nan"),
        "preds_por_gt": match.preds_per_gt,
        **match.extra,
    }


def match_rows(match: ImageMatch, iou_threshold: float) -> pd.DataFrame:
    """One row per object (predictions, then GTs); pair and IoU are filled for the TPs only."""
    gt_status, pred_status, valid = classify(match, iou_threshold)
    n_pred, n_gt = match.pred_ids.size, match.gt_ids.size
    pred_pair = np.full(n_pred, None, dtype=object)
    gt_pair = np.full(n_gt, None, dtype=object)
    pred_iou, gt_iou = np.full(n_pred, np.nan), np.full(n_gt, np.nan)
    pair_gt, pair_pred, pair_iou = match.pair_gt[valid], match.pair_pred[valid], match.pair_iou[valid]
    pred_pair[pair_pred], pred_iou[pair_pred] = match.gt_ids[pair_gt], pair_iou
    gt_pair[pair_gt], gt_iou[pair_gt] = match.pred_ids[pair_pred], pair_iou

    table = pd.DataFrame({
        "image_id": match.image_id,
        "grupo": match.group,
        "obj_tipo": ["pred"] * n_pred + ["gt"] * n_gt,
        "obj_id": np.concatenate([match.pred_ids, match.gt_ids]),
        "par_id": np.concatenate([pred_pair, gt_pair]),
        "iou": np.concatenate([pred_iou, gt_iou]),
        "status": np.concatenate([pred_status, gt_status]),
        "area_px": np.concatenate([match.pred_areas, match.gt_areas]),
    })
    if match.pred_bbox_ratio is not None:
        table["razao_poligono_bbox"] = np.concatenate([match.pred_bbox_ratio, np.full(n_gt, np.nan)])
    return table


def aggregate(per_image: pd.DataFrame) -> dict:
    """Per-image mean (with sample standard deviation) and pooled metrics of a per-image table."""
    means = {}
    for metric in METRICS:
        values = per_image[metric].dropna()
        means[metric] = {
            "media": float(values.mean()) if len(values) else float("nan"),
            "desvio_padrao": float(values.std(ddof=1)) if len(values) > 1 else float("nan"),
            "n_imagens_validas": int(len(values)),
        }
    tp, fp, fn = (int(per_image[column].sum()) for column in (TP, FP, FN))
    pooled = {TP: tp, FP: fp, FN: fn, **prf(tp, fp, fn)}
    if "n_ignored" in per_image:
        pooled["n_ignored"] = int(per_image["n_ignored"].sum())
    return {"n_imagens": int(len(per_image)), "media_por_imagem": means, "pooled": pooled}


def summarize(per_image: pd.DataFrame) -> dict:
    """`aggregate` over every image and over the images of each group."""
    groups = {str(group): aggregate(rows) for group, rows in per_image.groupby("grupo", sort=True)}
    return {"global": aggregate(per_image), "por_grupo": groups}


def sweep_iou(matches: Sequence[ImageMatch], thresholds: Sequence[float]) -> pd.DataFrame:
    """Per-image mean and pooled precision/recall/F1 at each IoU threshold, same rules otherwise."""
    rows = []
    for threshold in thresholds:
        result = aggregate(pd.DataFrame([image_row(match, threshold) for match in matches]))
        rows.append({
            "iou_limiar": threshold,
            **{f"{m}_media": result["media_por_imagem"][m]["media"] for m in METRICS},
            **{f"{m}_pooled": result["pooled"][m] for m in METRICS},
            **{key: result["pooled"][key] for key in (TP, FP, FN, "n_ignored")},
        })
    return pd.DataFrame(rows)
