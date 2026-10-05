from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict
from typing import Literal

from .threshold_methods import ThresholdMethod


class MaskResult(BaseModel):
    """Output of compute_ndvi_mask."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    method: Literal["NDVI", "GRAY", "NGRDI", "VARI", "ExG"]

    mask: np.ndarray

    threshold: float | None = None

    threshold_method: ThresholdMethod
