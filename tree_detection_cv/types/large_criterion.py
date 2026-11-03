"""Which conjunction defines a large-crown candidate (used for the ablation)."""

from __future__ import annotations

from enum import Enum


class LargeCriterion(str, Enum):
    SIZE_ONLY = "size_only"  # area > T_size
    CV = "cv"  # area > T_size AND cv > T_cv
    ADHERENCE = "adherence"  # area > T_size AND adherence < T_adh
    CV_AND_ADHERENCE = "cv_and_adherence"  # all three

    def __str__(self) -> str:
        return self.value
