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

    # Index the vegetation mask (mask/threshold fields) was computed from
    vegetation_index: VegetationIndex
    mask: np.ndarray
    threshold: float | np.ndarray
    threshold_method: ThresholdMethod
