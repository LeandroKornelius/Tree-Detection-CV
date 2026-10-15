"""Reference-free indicators and evaluation against reference annotations."""

from .reference import (
    box_iou,
    evaluate_against_boxes,
    evaluate_against_masks,
    load_yolo_boxes,
    segment_boxes,
)
from .segments import filter_by_area, segment_table, shape_solidity, summary_indicators

__all__ = [
    "box_iou",
    "evaluate_against_boxes",
    "evaluate_against_masks",
    "filter_by_area",
    "load_yolo_boxes",
    "segment_boxes",
    "segment_table",
    "shape_solidity",
    "summary_indicators",
]
