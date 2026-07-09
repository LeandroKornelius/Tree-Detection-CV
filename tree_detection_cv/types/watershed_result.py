from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict

from .threshold_methods import ThresholdMethod


class WatershedResult(BaseModel):
    """Output of `segment_watershed`, keeping every intermediate artifact
    needed to audit or plot a run (mirrors the panels in the notebooks)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    labels: np.ndarray
    n_segments: int
    n_markers: int

    ndvi_mask: np.ndarray
    ndvi_threshold: float
    ndvi_method: ThresholdMethod

    binary_mask: np.ndarray
    gray_threshold: float
    gray_method: ThresholdMethod

    distance: np.ndarray
    """Distance transform of `binary_mask`, the input to the watershed call itself."""
