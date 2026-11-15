"""Ground truth, predictions and their one-to-one assignment on one image."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict


class ImageMatch(BaseModel):
    """
    Everything the metrics need, independent of the IoU threshold: the Hungarian assignment
    is computed once and the threshold only decides which of its pairs are valid.
    """

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    image_id: str
    group: str  # NEON site or OAM-TCD biome index

    gt_ids: np.ndarray  # (n_gt,)
    gt_areas: np.ndarray  # (n_gt,) px
    pred_ids: np.ndarray  # (n_pred,) segment labels
    pred_areas: np.ndarray  # (n_pred,) px
    pred_ignorable: np.ndarray  # (n_pred,) bool: IGNORED when left without a pair (OAM canopy)
    pred_bbox_ratio: np.ndarray | None = None  # (n_pred,) segment area / bbox area (NEON)

    # Hungarian pairs with IoU > 0, as positions in the gt_* / pred_* arrays
    pair_gt: np.ndarray
    pair_pred: np.ndarray
    pair_iou: np.ndarray

    preds_per_gt: float  # mean number of predictions with IoU > 0 per GT; NaN without GT
    extra: dict[str, int | float] = {}  # dataset-specific per-image columns
