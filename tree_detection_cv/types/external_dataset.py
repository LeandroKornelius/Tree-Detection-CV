"""External datasets with ground truth used to evaluate the full pipeline."""

from __future__ import annotations

from enum import Enum


class ExternalDataset(str, Enum):
    NEON = "neon"  # NeonTreeEvaluation, 10 cm RGB, bounding-box crowns
    OAM_TCD = "oam_tcd"  # OAM-TCD, 10 cm RGB, polygon crowns + ignored canopy groups

    def __str__(self) -> str:
        return self.value
