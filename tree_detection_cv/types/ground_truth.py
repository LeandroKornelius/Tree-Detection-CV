"""Common ground-truth format, independent of the source dataset."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict


class GTCrown(BaseModel):
    """One reference crown, stored as a boolean crop of its bbox."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    bbox: tuple[int, int, int, int]  # (min_row, min_col, max_row, max_col), max exclusive
    mask: np.ndarray  # bool crop of shape
    is_box: bool  # True when the annotation is a bounding box (NEON)

    @property
    def area(self) -> int:
        return int(self.mask.sum())

    @property
    def center(self) -> tuple[int, int]:
        """Centre of the bbox, in image coordinates."""
        r0, c0, r1, c1 = self.bbox
        return (r0 + r1 - 1) // 2, (c0 + c1 - 1) // 2


class GroundTruth(BaseModel):
    """All reference crowns of one image."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    crowns: list[GTCrown]
    image_shape: tuple[int, int] # (height, width)
    ignore_mask: np.ndarray | None = None  # Provides a way to exclude regions from evaluation e.g. OAM-TCD group-canopy regions or overlapping crowns
    exhaustive: bool = True  # False when only some crowns are annotated

    def __len__(self) -> int:
        return len(self.crowns)
