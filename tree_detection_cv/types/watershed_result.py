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

    # Index the vegetation mask (mask/threshold fields) was computed from
    vegetation_index: VegetationIndex
    mask: np.ndarray
    threshold: float | np.ndarray
    threshold_method: ThresholdMethod

    # Grayscale mask (None when disabled): grayscale of the vegetation pixels thresholded
    gray_mask: np.ndarray | None = None
    gray_threshold: float | np.ndarray | None = None
    gray_threshold_method: ThresholdMethod | None = None

    # Mask actually segmented: vegetation mask AND grayscale mask (the vegetation mask when disabled)
    segmentation_mask: np.ndarray

    # Inverted grayscale flooded by watershed
    surface: np.ndarray

    # Distance transform of the segmentation mask; its peaks are the markers
    distance: np.ndarray