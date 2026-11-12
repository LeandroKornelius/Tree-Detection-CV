"""Detection metrics of one image at one IoU threshold."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class DetectionScores(BaseModel):
    """NaN marks an undefined metric (e.g. recall of an image with no reference)."""

    model_config = ConfigDict(frozen=True)

    n_predictions: int
    n_references: int
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float
    mean_iou: float  # over the true positives
    prediction_reference_ratio: float
    over_segmented_fraction: float  # references covered by more than one segment
    under_segmented_fraction: float  # segments covering more than one reference
