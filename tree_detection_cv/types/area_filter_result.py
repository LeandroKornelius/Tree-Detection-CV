from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict


class AreaFilterResult(BaseModel):
    """Output of `filter_by_area`."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    labels: np.ndarray
    """Original `labels`, with out-of-range segments zeroed out."""

    valid_mask: np.ndarray
    """Boolean array, True where a pixel belongs to a kept segment."""

    valid_regions: list[Any]
    """`skimage.measure.regionprops` entries for every segment kept — gives
    `.area`, `.centroid`, `.bbox`, etc. for downstream analysis or plotting.
    (Typed as `Any`: `RegionProperties` isn't part of skimage's public API.)"""
