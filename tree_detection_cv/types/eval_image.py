"""One external image ready to be evaluated."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict

from .external_dataset import ExternalDataset
from .ground_truth import GroundTruth


class EvalImage(BaseModel):
    """RGB pixels, reference crowns and scale of one external image."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    dataset: ExternalDataset
    image_id: str
    group: str  # NEON site or OAM-TCD biome name, for per-group summaries
    rgb: np.ndarray  # (H, W, 3) uint8
    gt: GroundTruth
    gsd_m: float
