"""Everything one call of `classify_segments` produced."""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, ConfigDict

from .large_criterion import LargeCriterion
from .robust_threshold import RobustThreshold
from .segment_class import SegmentClass


class CrownFilterResult(BaseModel):
    """Output of `classify_segments` / `run_crown_filter`."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    table: pd.DataFrame  # descriptors + `segment_class`, indexed by label
    t_small: RobustThreshold  # area, log, lower
    t_large_size: RobustThreshold  # area, log, upper
    t_large_cv: RobustThreshold  # cv, linear, upper
    t_large_adherence: RobustThreshold  # adherence, linear, lower
    criterion: LargeCriterion
    k_small: float
    k_large: float

    def counts(self) -> pd.Series:
        """Number of segments per class (all four classes always present)."""
        order = [c.value for c in SegmentClass]
        return self.table["segment_class"].value_counts().reindex(order, fill_value=0)
