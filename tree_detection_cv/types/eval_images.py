"""One image of an external dataset with the ground truth of the evaluation protocol."""

from __future__ import annotations

import numpy as np
from pydantic import BaseModel, ConfigDict

from .ground_truth import GTCrown


class NeonEvalImage(BaseModel):
    """NeonTreeEvaluation image with its image-annotated crowns (bounding boxes)."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    image_id: str  # file stem
    site: str
    rgb: np.ndarray  # (H, W, 3) uint8
    boxes: np.ndarray  # (n, 4) float, (xmin, ymin, xmax, ymax) in pixel coordinates
    box_ids: np.ndarray  # (n,) row of each box in benchmark_annotations.csv


class OamEvalImage(BaseModel):
    """OAM-TCD tile: tree instances (GT), canopy regions (ignore rule) and semantic mask."""

    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    image_id: str
    biome_id: int
    rgb: np.ndarray  # (H, W, 3) uint8
    trees: list[GTCrown]  # rasterized `tree` instances
    tree_ids: list[int]  # COCO annotation id of each tree
    canopy: np.ndarray  # (H, W) bool, union of the `canopy` annotations
    semantic: np.ndarray  # (H, W) bool, binarized semantic mask shipped with the dataset
    n_empty_trees: int = 0  # tree annotations discarded because they rasterize to 0 px
