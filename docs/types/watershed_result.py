from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict

from .threshold_methods import ThresholdMethod
from .vegetation_index import VegetationIndex
from .watershed_markers import WatershedMarkers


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

    # Distance transform of the mask the markers are placed on (ndvi_mask, or its solid shape)
    distance: np.ndarray

    # How the markers were placed, the mask they were placed on and flooded over, and the field
    # whose maxima are the markers (the distance map, or the smoothed grayscale for BRIGHTNESS)
    markers_method: WatershedMarkers = WatershedMarkers.DISTANCE
    marker_mask: np.ndarray | None = None
    marker_field: np.ndarray | None = None
