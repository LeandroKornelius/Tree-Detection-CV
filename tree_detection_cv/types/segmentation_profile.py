"""Segmentation configuration of one dataset: vegetation index, threshold, algorithm and post-processing parameters."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from .large_criterion import LargeCriterion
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


class CrownFilterProfile(BaseModel):
    """
    Post-processing of the segments (starshaper): segments below `min_area` are removed
    first, then the crown filter classifies the remaining ones with `k_small`, `k_large` and
    `criterion`. The filter is switched off on images with fewer than `min_segments` segments
    outside the border.
    """

    model_config = ConfigDict(frozen=True)

    min_area: Annotated[int, Field(gt=0)] | None = None  # px; None disables the area cut
    k_small: Annotated[float, Field(ge=0)]
    k_large: Annotated[float, Field(ge=0)]
    criterion: LargeCriterion
    min_segments: Annotated[int, Field(ge=1)]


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
    crown_filter: CrownFilterProfile
