"""Every intermediate artifact of one pipeline configuration on one image."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict

from .crown_filter_result import CrownFilterResult
from .segmentation_types import SegmentationAlgorithm
from .threshold_methods import ThresholdMethod
from .vegetation_index import VegetationIndex


class PipelineStages(BaseModel):
    """Output of `run_stages`: kept in memory only, used by the metrics and the stage figures."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    index: VegetationIndex
    method: ThresholdMethod  # requested threshold method
    method_used: ThresholdMethod  # differs from `method` when the fallback was used
    algorithm: SegmentationAlgorithm

    index_raster: np.ndarray
    mask: np.ndarray
    raw_labels: np.ndarray
    crown: CrownFilterResult
    filtered: dict[str, np.ndarray]  # filter name -> labels after that filter ("none" = raw)
    classes: dict[str, pd.DataFrame]  # filter name -> class table (absent for "none")
