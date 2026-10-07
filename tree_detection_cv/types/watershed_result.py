from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict

from .threshold_methods import ThresholdMethod


class WatershedResult(BaseModel):
    """Output of segment_watershed, keeping every intermediate artifact"""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    labels: np.ndarray
    n_segments: int
    n_markers: int

    ndvi_mask: np.ndarray
    ndvi_threshold: float | np.ndarray
    ndvi_method: ThresholdMethod

    # Inverted grayscale flooded by watershed
    surface: np.ndarray

    # Distance transform of the NDVI mask; its peaks are the markers
    distance: np.ndarray