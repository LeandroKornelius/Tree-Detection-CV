from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict

from .threshold_methods import ThresholdMethod
from .vegetation_index import VegetationIndex


class SlicResult(BaseModel):
    """Output of segment_slic."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    labels: np.ndarray
    n_segments: int
    masked_rgb: np.ndarray

    # Index the vegetation mask (ndvi_* fields) was computed from
    vegetation_index: VegetationIndex
    ndvi_mask: np.ndarray
    ndvi_threshold: float | np.ndarray
    ndvi_method: ThresholdMethod
