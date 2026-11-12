"""Pixel overlap between the reference crowns and the segments of one image."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict


class OverlapMatrix(BaseModel):
    """Rows are references, columns are segments."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    intersection: np.ndarray  # (n_references, n_segments), px
    reference_areas: np.ndarray  # (n_references,), px
    segment_areas: np.ndarray  # (n_segments,), px
    segment_ids: np.ndarray  # (n_segments,), label of each column

    @property
    def iou(self) -> np.ndarray:
        union = self.reference_areas[:, None] + self.segment_areas[None, :] - self.intersection
        return np.divide(
            self.intersection, union, out=np.zeros(union.shape, dtype=float), where=union > 0
        )
