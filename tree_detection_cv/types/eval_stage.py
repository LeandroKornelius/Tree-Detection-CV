"""Stage of the pipeline whose segments are evaluated on the external datasets."""

from __future__ import annotations

from enum import Enum


class EvalStage(str, Enum):
    RAW = "raw"  # labels straight out of the segmentation
    STARSHAPER = "starshaper"  # after the crown filter: LARGE_CANDIDATE split, SMALL removed

    def __str__(self) -> str:
        return self.value
