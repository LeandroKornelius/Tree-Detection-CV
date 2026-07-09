from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict


class AreaFilterResult(BaseModel):
    """Output of filter_by_area."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    labels: np.ndarray

    valid_mask: np.ndarray

    valid_regions: list[Any]
