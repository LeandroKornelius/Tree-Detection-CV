"""
Robust (median / MAD) thresholds.

    x      = ln(values) if log_space else values
    m      = med(x)
    spread = c · med(|x - m|)
    T      = m - k·spread   (lower)   or   m + k·spread   (upper)
    value  = exp(T) if log_space else T
"""

from __future__ import annotations

from typing import Literal

import numpy as np

from ..config import CROWN_FILTER_MAD_SCALE, CROWN_FILTER_MIN_SEGMENTS
from ..types.robust_threshold import RobustThreshold


def robust_threshold(
    values,
    k: float,
    side: Literal["lower", "upper"],
    log_space: bool = False,
    scale: float = CROWN_FILTER_MAD_SCALE,
    min_n: int = CROWN_FILTER_MIN_SEGMENTS,
) -> RobustThreshold:
    """
    Builds a median/MAD threshold from `values` (NaN/inf are dropped; in log space,
    non-positive values are dropped too).

    The threshold is invalid when fewer than `min_n` values remain or the MAD is 0
    (e.g. many identical values). An invalid threshold gets value = -inf (lower) or
    +inf (upper), so `RobustThreshold.flags` never fires for it — the rule is
    switched off without any special-casing in the classifier.
    """
    if side not in ("lower", "upper"):
        raise ValueError("side must be 'lower' or 'upper'.")
    if k < 0:
        raise ValueError("k must be >= 0.")

    x = np.asarray(values, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if log_space:
        x = np.log(x[x > 0])
    n = int(x.size)

    if n == 0:
        center = spread = float("nan")
    else:
        center = float(np.median(x))
        spread = float(scale * np.median(np.abs(x - center)))

    valid = n >= min_n and np.isfinite(spread) and spread > 0
    if valid:
        bound = center - k * spread if side == "lower" else center + k * spread
        value = float(np.exp(bound)) if log_space else float(bound)
    else:
        value = float("-inf") if side == "lower" else float("inf")

    return RobustThreshold(
        center=center,
        spread=spread,
        k=float(k),
        side=side,
        log_space=log_space,
        value=value,
        n=n,
        valid=bool(valid),
    )
