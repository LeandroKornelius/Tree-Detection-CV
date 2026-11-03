"""
Evaluation of the crown filter itself, independent of the rest of the pipeline.

Large flag:  flagged (LARGE_CANDIDATE) vs real fusion (N_S >= 2)
Small flag:  SMALL segments that matched a reference crown (IoU > 0.5) = wrong removals
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from ..config import CROWN_FILTER_K_SMALL, CROWN_FILTER_MAD_SCALE, CROWN_FILTER_MIN_SEGMENTS
from ..postprocessing.crown_filter import classify_segments
from ..types.large_criterion import LargeCriterion
from ..types.segment_class import SegmentClass

COUNT_COLUMNS = ("tp", "fp_single", "fp_none", "fn", "tn")


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion; (nan, nan) when n == 0."""
    if n == 0:
        return float("nan"), float("nan")
    p = successes / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return float(center - half), float(center + half)


def _rates(c: dict) -> dict:
    """Precision/recall (+ Wilson CIs) from the five counts."""
    flagged = c["tp"] + c["fp_single"] + c["fp_none"]
    fusions = c["tp"] + c["fn"]
    out = dict(c)
    out["n_flagged"], out["n_fusions"] = flagged, fusions
    out["precision"] = c["tp"] / flagged if flagged else np.nan
    out["precision_lo"], out["precision_hi"] = wilson_interval(c["tp"], flagged)
    out["recall"] = c["tp"] / fusions if fusions else np.nan
    out["recall_lo"], out["recall_hi"] = wilson_interval(c["tp"], fusions)
    # Ignoring flags on segments with no reference crown (a mask problem, not a filter one)
    with_ref = c["tp"] + c["fp_single"]
    out["precision_with_ref"] = c["tp"] / with_ref if with_ref else np.nan
    return out


def flag_confusion(
    table: pd.DataFrame, n_contained: pd.Series, excluded: pd.Series | None = None
) -> dict:
    """
    Confusion of the large-crown flag over eligible segments: not touching the
    border and not excluded. False positives are split into fp_single (N_S = 1:
    descriptor error, e.g. a big elongated crown) and fp_none (N_S = 0: no
    reference inside).

    Eligibility uses the `touches_border` column, never the assigned class, so
    every filter (crown filter, each area protocol) is scored on the SAME segment
    population. A SMALL segment simply counts as "not flagged".
    """
    if "touches_border" not in table.columns:
        raise ValueError("Class table needs a `touches_border` column.")
    n_s = n_contained.reindex(table.index, fill_value=0).to_numpy()
    cls = table["segment_class"].to_numpy()
    eligible = ~table["touches_border"].to_numpy(dtype=bool)
    if excluded is not None:
        eligible &= ~excluded.reindex(table.index, fill_value=False).to_numpy(bool)

    flagged = (cls == SegmentClass.LARGE_CANDIDATE.value) & eligible
    fusion = (n_s >= 2) & eligible
    counts = {
        "tp": int(np.sum(flagged & fusion)),
        "fp_single": int(np.sum(flagged & (n_s == 1))),
        "fp_none": int(np.sum(flagged & (n_s == 0))),
        "fn": int(np.sum(~flagged & fusion)),
        "tn": int(np.sum(eligible & ~flagged & ~fusion)),
    }
    return _rates(counts)


def small_removal_errors(table: pd.DataFrame, matches: pd.DataFrame) -> dict:
    """How many SMALL segments were actually correct crowns (matched with IoU > thr)."""
    small = table.index[table["segment_class"] == SegmentClass.SMALL.value]
    wrong = int(np.isin(small, matches["label"].to_numpy()).sum())
    return {"n_small": len(small), "n_small_matched": wrong,
            "small_matched_rate": wrong / len(small) if len(small) else np.nan}


def sweep_k(
    desc: pd.DataFrame,
    n_contained: pd.Series,
    excluded: pd.Series | None = None,
    k_values: Iterable[float] = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5),
    criteria: Iterable[LargeCriterion] = tuple(LargeCriterion),
    k_small: float = CROWN_FILTER_K_SMALL,
    scale: float = CROWN_FILTER_MAD_SCALE,
    min_segments: int = CROWN_FILTER_MIN_SEGMENTS,
) -> pd.DataFrame:
    """
    One row per (criterion, k_large) for ONE image. Concatenate the frames of all
    images (adding an `image` column) and use `aggregate_confusion` to pool them.
    """
    rows = []
    for crit in criteria:
        for k in k_values:
            res = classify_segments(desc, k_small, k, crit, scale, min_segments)
            row = flag_confusion(res.table, n_contained, excluded)
            row.update(criterion=LargeCriterion(crit).value, k=float(k),
                       large_valid=res.t_large_size.valid)
            rows.append(row)
    return pd.DataFrame(rows)


def aggregate_confusion(
    sweep: pd.DataFrame, by: Iterable[str] = ("criterion", "k")
) -> pd.DataFrame:
    """Sums the counts over images and recomputes the rates (pooled, not averaged)."""
    summed = sweep.groupby(list(by), as_index=False)[list(COUNT_COLUMNS)].sum()
    rows = [dict(zip(by, keys)) | _rates(dict(zip(COUNT_COLUMNS, counts)))
            for keys, counts in zip(summed[list(by)].itertuples(index=False, name=None),
                                    summed[list(COUNT_COLUMNS)].itertuples(index=False, name=None))]
    return pd.DataFrame(rows)
