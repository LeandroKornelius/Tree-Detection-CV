"""
Area-based segment filtering.

Both segmentation algorithms produce a labels array with the same convention (0 = background, each segment a distinct positive integer).
This is the step that turns raw segments/superpixels into tree-crown candidates and applies a area filter according to the specified protocol.

`protocol_classes` expresses the same rule as a class table (the output format of
the crown filter), so both filters go through the same `apply_classes`, plots and
evaluation:

    area <  min_area  -> SMALL
    area >  max_area  -> LARGE_CANDIDATE
    otherwise         -> NORMAL

Removing (SMALL, LARGE_CANDIDATE) reproduces `filter_by_protocol` exactly. Unlike the
crown filter, the protocol filter has no BORDER class: border segments are judged by
area as before. The `touches_border` column is still included, so the evaluation can
use the same segment population for both filters.
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
import pandas as pd
from pydantic import ConfigDict, Field, validate_call
from skimage.measure import regionprops

from ..types.area_filter_result import AreaFilterResult
from ..types.area_protocol import DEFAULT_AREA_PROTOCOLS, AreaProtocol
from ..types.segment_class import SegmentClass
from .descriptors import touches_border

PROTOCOL_REMOVED_CLASSES: tuple[SegmentClass, ...] = (
    SegmentClass.SMALL,
    SegmentClass.LARGE_CANDIDATE,
)
"""Classes to pass to `apply_classes` to reproduce the original protocol filter."""


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def filter_by_area(
    labels: np.ndarray,
    min_area: Annotated[int, Field(ge=0)],
    max_area: Annotated[int, Field(gt=0)],
) -> AreaFilterResult:
    """
    Keeps only segments whose pixel area falls within [min_area, max_area].
    """
    if max_area <= min_area:
        raise ValueError(f"max_area ({max_area}) must be greater than min_area ({min_area})")

    valid_regions = [region for region in regionprops(labels) if min_area <= region.area <= max_area]
    valid_labels = [region.label for region in valid_regions]
    valid_mask = np.isin(labels, valid_labels)
    filtered_labels = np.where(valid_mask, labels, 0)

    return AreaFilterResult(labels=filtered_labels, valid_mask=valid_mask, valid_regions=valid_regions)


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def remove_small_segments(labels: np.ndarray, min_area: Annotated[int, Field(gt=0)]) -> np.ndarray:
    """
    Returns a copy of `labels` without the segments below `min_area` pixels. Labels are not
    renumbered, as in `apply_classes`.
    """
    labels = np.asarray(labels)
    ids, areas = np.unique(labels[labels > 0], return_counts=True)
    lut = np.arange(int(labels.max(initial=0)) + 1, dtype=labels.dtype)
    lut[ids[areas < min_area]] = 0
    return lut[labels]


def filter_by_protocol(labels: np.ndarray, protocol: AreaProtocol) -> AreaFilterResult:
    """`filter_by_area` using a named `AreaProtocol`'s bounds."""
    return filter_by_area(labels, protocol.min_area, protocol.max_area)


def filter_by_protocols(
    labels: np.ndarray,
    protocols: tuple[AreaProtocol, ...] = DEFAULT_AREA_PROTOCOLS,
) -> dict[str, AreaFilterResult]:
    """
    Applies every protocol in protocols to the same labels array and returns a dict of results keyed by protocol name.
    """
    return {protocol.name: filter_by_protocol(labels, protocol) for protocol in protocols}


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def protocol_classes(labels: np.ndarray, protocol: AreaProtocol) -> pd.DataFrame:
    """
    Class table of a protocol, indexed by label, with columns
    `area`, `touches_border`, `segment_class` (string values of `SegmentClass`).

    Same index and class column as `CrownFilterResult.table`, so it plugs into
    `apply_classes`, `plot_segment_classes`, `flag_confusion` and
    `small_removal_errors` unchanged.
    """
    shape = labels.shape
    rows = [
        (int(r.label), int(r.area), touches_border(r.bbox, shape))
        for r in regionprops(labels)
    ]
    table = pd.DataFrame(rows, columns=["label", "area", "touches_border"]).set_index("label")
    table["touches_border"] = table["touches_border"].astype(bool)

    area = table["area"].to_numpy()
    classes = np.full(len(table), SegmentClass.NORMAL.value, dtype=object)
    classes[area < protocol.min_area] = SegmentClass.SMALL.value
    classes[area > protocol.max_area] = SegmentClass.LARGE_CANDIDATE.value
    table["segment_class"] = classes
    return table


def protocols_classes(
    labels: np.ndarray,
    protocols: tuple[AreaProtocol, ...] = DEFAULT_AREA_PROTOCOLS,
) -> dict[str, pd.DataFrame]:
    """`protocol_classes` for every protocol, keyed by protocol name."""
    return {protocol.name: protocol_classes(labels, protocol) for protocol in protocols}
