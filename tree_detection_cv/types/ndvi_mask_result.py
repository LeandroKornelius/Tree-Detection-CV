from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict

from .threshold_methods import ThresholdMethod


class NdviMaskResult(BaseModel):
    """Output of compute_ndvi_mask."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    mask: np.ndarray

    threshold: float

    method: ThresholdMethod
