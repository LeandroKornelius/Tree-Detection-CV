"""Segmentation configuration of one dataset: vegetation index, threshold and algorithm parameters."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from .threshold_methods import ThresholdMethod
from .vegetation_index import VegetationIndex


class WatershedProfile(BaseModel):
    model_config = ConfigDict(frozen=True)

    threshold_method: ThresholdMethod
    min_distance: Annotated[int, Field(gt=0)]  # px
    # Global method of the grayscale mask intersected with the vegetation mask; None disables it
    gray_threshold_method: ThresholdMethod | None = None


class SlicProfile(BaseModel):
    model_config = ConfigDict(frozen=True)

    threshold_method: ThresholdMethod
    n_segments: Annotated[int, Field(gt=0)]
    compactness: Annotated[float, Field(gt=0)]
    sigma: Annotated[float, Field(ge=0)]  # px


class SegmentationProfile(BaseModel):
    """
    Parameters the pipeline uses on one dataset. The pixel parameters are expressed at
    `gsd_m`; the windows of the local threshold methods (config values, set at the project
    GSD) are converted to it.
    """

    model_config = ConfigDict(frozen=True)

    index: VegetationIndex
    gsd_m: Annotated[float, Field(gt=0)]
    watershed: WatershedProfile
    slic: SlicProfile
