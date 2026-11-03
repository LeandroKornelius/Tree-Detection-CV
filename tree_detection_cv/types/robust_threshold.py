"""A median/MAD threshold that carries everything needed to reconstruct it."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict


class RobustThreshold(BaseModel):
    """
    Output of `robust_threshold`. `value` is always in the original unit
    (pixels, CV, adherence) and is -inf/+inf when the threshold is invalid.
    """

    model_config = ConfigDict(frozen=True)

    center: float  # median, in the space where it was computed (ln if log_space)
    spread: float  # c * MAD, same space as `center`
    k: float
    side: Literal["lower", "upper"]
    log_space: bool
    value: float  # threshold in the ORIGINAL unit; -inf/+inf when invalid
    n: int  # number of finite values used
    valid: bool  # False when n < min_n or MAD == 0

    def flags(self, values) -> np.ndarray:
        """
        Boolean array: True where `values` lie beyond the threshold
        (strictly below for "lower", strictly above for "upper").
        An invalid threshold never flags anything (value is ±inf). NaN never flags.
        """
        x = np.asarray(values, dtype=float)
        with np.errstate(invalid="ignore"):
            return x < self.value if self.side == "lower" else x > self.value

    @property
    def typical(self) -> float:
        """The median back in the original unit (e.g. typical crown area in px)."""
        return float(np.exp(self.center)) if self.log_space else float(self.center)
