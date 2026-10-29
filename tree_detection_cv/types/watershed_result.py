from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict

from .threshold_methods import ThresholdMethod
from .vegetation_index import VegetationIndex


class WatershedResult(BaseModel):
    """Output of segment_watershed, keeping every intermediate artifact"""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    labels: np.ndarray
    n_segments: int
    n_markers: int

    # Index the vegetation mask (ndvi_* fields) was computed from
    vegetation_index: VegetationIndex
    ndvi_mask: np.ndarray
    ndvi_threshold: float | np.ndarray
    ndvi_method: ThresholdMethod

    # Inverted grayscale flooded by watershed
    surface: np.ndarray

    # Distance transform (smoothed) of the marker mask; its peaks are the markers
    distance: np.ndarray

    # Solid crown shape the markers are taken from and the flooding runs over (the NDVI mask
    # closed and with holes filled); equals ndvi_mask when the marker settings are all 0
    marker_mask: np.ndarray | None = None
