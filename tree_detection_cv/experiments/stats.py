"""
Statistics for comparing configurations over the same images (paired design, images = blocks).

    describe           mean, sd, median, IQR and n per group (scene x configuration).
    friedman           omnibus test over k configurations, with Kendall's W as effect size.
    pairwise_wilcoxon  Wilcoxon signed-rank for each pair (or each config vs a reference), Holm
                       correction, rank-biserial correlation and a bootstrap 95% CI of the median
                       paired difference (images resampled with replacement).

With ~18 test images these tests have little power: report effect sizes and CIs, not only p.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


def describe(df: pd.DataFrame, value: str, by: list[str]) -> pd.DataFrame:
    g = df.groupby(by)[value]
    out = pd.DataFrame({
        "n": g.count(),
        "mean": g.mean(),
        "sd": g.std(ddof=1),
        "median": g.median(),
        "q1": g.quantile(0.25),
        "q3": g.quantile(0.75),
    })
    return out.round(4)


def _wide(df: pd.DataFrame, value: str, block: str, treatment: str) -> pd.DataFrame:
    """blocks x treatments, keeping only blocks with every treatment present."""
    return df.pivot_table(index=block, columns=treatment, values=value, aggfunc="mean").dropna()


def friedman(df: pd.DataFrame, value: str, block: str = "image", treatment: str = "config") -> dict:
    wide = _wide(df, value, block, treatment)
    n, k = wide.shape
    if n < 2 or k < 3:
        return {"n_blocks": n, "k": k, "statistic": np.nan, "p": np.nan, "kendall_w": np.nan}
    stat, p = stats.friedmanchisquare(*[wide[c].to_numpy() for c in wide.columns])
    return {"n_blocks": n, "k": k, "statistic": round(float(stat), 4), "p": float(p),
            "kendall_w": round(float(stat / (n * (k - 1))), 4)}


def holm(pvalues: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adjusted = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adjusted[i] = min(running, 1.0)
    return adjusted.tolist()


def _rank_biserial(d: np.ndarray) -> float:
    d = d[d != 0]
    if d.size == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(d))
    return float((ranks[d > 0].sum() - ranks[d < 0].sum()) / ranks.sum())


def _bootstrap_median(d: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    meds = np.median(d[rng.integers(0, d.size, (n_boot, d.size))], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def pairwise_wilcoxon(df: pd.DataFrame, value: str, block: str = "image", treatment: str = "config",
                      reference: str | None = None, n_boot: int = 5000, seed: int = 0) -> pd.DataFrame:
    """One row per comparison a - b (b = `reference` when given): paired differences of `value`."""
    wide = _wide(df, value, block, treatment)
    cols = list(wide.columns)
    pairs = [(c, reference) for c in cols if c != reference] if reference else list(combinations(cols, 2))
    rows = []
    for a, b in pairs:
        d = (wide[a] - wide[b]).to_numpy()
        if np.allclose(d, 0):
            p = 1.0
        else:
            p = float(stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
        lo, hi = _bootstrap_median(d, n_boot, seed) if d.size else (np.nan, np.nan)
        rows.append({"a": a, "b": b, "n": int(d.size), "median_diff": float(np.median(d)),
                     "ci95_low": lo, "ci95_high": hi, "rank_biserial": _rank_biserial(d), "p": p})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm(out["p"].tolist())
    return out.round(5)
