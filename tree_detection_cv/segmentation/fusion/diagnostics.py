"""
Diagnostics of a fusion configuration on one image, before running it.

`pair_table` lists every pair of adjacent superpixels with the quantities the vetoes look at,
so it is easy to see which criterion is blocking (or allowing) the merges.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ._regions import adjacent_pairs, lab_features, mean_std, region_sums


def pair_table(rgb: np.ndarray, labels: np.ndarray, lightness_weight: float = 0.5) -> pd.DataFrame:
    """
    One row per adjacent pair (a, b): colour distance, std of each part and of the union, area of
    the union. Colour in CIELAB with L* multiplied by `lightness_weight`.
    """
    lab = lab_features(rgb, lightness_weight)
    n, s, s2 = region_sums(lab, labels)
    rows = []
    for a, b in adjacent_pairs(labels).tolist():
        std_a, std_b = mean_std(n[a], s[a], s2[a]), mean_std(n[b], s[b], s2[b])
        rows.append(
            {
                "a": a,
                "b": b,
                "color_distance": float(np.linalg.norm(s[a] / n[a] - s[b] / n[b])),
                "std_a": std_a,
                "std_b": std_b,
                "std_union": mean_std(n[a] + n[b], s[a] + s[b], s2[a] + s2[b]),
                "area_union": int(n[a] + n[b]),
            }
        )
    table = pd.DataFrame(rows)
    if not table.empty:
        table["std_increase"] = table["std_union"] - table[["std_a", "std_b"]].max(axis=1)
    return table


def pass_rates(
    table: pd.DataFrame,
    color_threshold: float,
    max_std: float | None = None,
    max_std_increase: float | None = None,
    max_area: int | None = None,
) -> pd.Series:
    """Share of adjacent pairs passing each criterion of the constrained merge, and all of them."""
    ok = {
        "color": table["color_distance"] < color_threshold,
        "max_std": table["std_union"] <= max_std if max_std is not None else None,
        "max_std_increase": (
            table["std_increase"] <= max_std_increase if max_std_increase is not None else None
        ),
        "max_area": table["area_union"] <= max_area if max_area is not None else None,
    }
    active = {k: v for k, v in ok.items() if v is not None}
    every = np.logical_and.reduce(list(active.values()))
    return pd.Series(
        {**{k: float(v.mean()) for k, v in active.items()}, "all": float(every.mean())}
    )
