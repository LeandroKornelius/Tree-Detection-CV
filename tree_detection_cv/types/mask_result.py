from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict

from .threshold_methods import ThresholdMethod
from .vegetation_index import VegetationIndex


class MaskResult(BaseModel):
    """Output of compute_vegetation_mask."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    index: VegetationIndex

    mask: np.ndarray

    threshold: float | np.ndarray

    threshold_method: ThresholdMethod
