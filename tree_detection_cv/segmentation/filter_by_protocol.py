"""
Area-based segment filtering.

`segment_watershed` and `segment_slic` both return a `labels` array with the
same convention (0 = background, each segment a distinct positive integer),
so a single filter works on either without caring which algorithm produced
it. This is the step that turns raw segments/superpixels into tree-crown
*candidates*: anything too small is noise, anything too large is likely
several fused crowns — matches `apply_protocol()` in notebooks/pipeline.ipynb.

    from tree_detection_cv.segmentation.watershed import segment_watershed
    from tree_detection_cv.segmentation.slic import segment_slic
    from tree_detection_cv.segmentation.filter_by_protocol import filter_by_protocols

    result_ws   = segment_watershed(rgb, ndvi)
    result_slic = segment_slic(rgb, ndvi)

    by_protocol_ws   = filter_by_protocols(result_ws.labels)
    by_protocol_slic = filter_by_protocols(result_slic.labels)
    # {"P1": AreaFilterResult(...), "P2": ..., ...} for each algorithm,
    # directly comparable since both used the same bounds.
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import ConfigDict, Field, validate_call
from skimage.measure import regionprops

from ..types.area_filter_result import AreaFilterResult
from ..types.area_protocol import DEFAULT_AREA_PROTOCOLS, AreaProtocol


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def filter_by_area(
    labels: np.ndarray,
    min_area: Annotated[int, Field(ge=0)],
    max_area: Annotated[int, Field(gt=0)],
) -> AreaFilterResult:
    """
    Keeps only segments whose pixel area falls within [min_area, max_area].

    `labels` must follow the 0-is-background convention (`regionprops`
    already ignores label 0), which is exactly what `WatershedResult.labels`
    and `SlicResult.labels` provide.
    """
    if max_area <= min_area:
        raise ValueError(f"max_area ({max_area}) must be greater than min_area ({min_area})")

    valid_regions = [region for region in regionprops(labels) if min_area <= region.area <= max_area]
    valid_labels = [region.label for region in valid_regions]
    valid_mask = np.isin(labels, valid_labels)
    filtered_labels = np.where(valid_mask, labels, 0)

    return AreaFilterResult(labels=filtered_labels, valid_mask=valid_mask, valid_regions=valid_regions)


def filter_by_protocol(labels: np.ndarray, protocol: AreaProtocol) -> AreaFilterResult:
    """`filter_by_area` using a named `AreaProtocol`'s bounds."""
    return filter_by_area(labels, protocol.min_area, protocol.max_area)


def filter_by_protocols(
    labels: np.ndarray,
    protocols: tuple[AreaProtocol, ...] = DEFAULT_AREA_PROTOCOLS,
) -> dict[str, AreaFilterResult]:
    """
    Applies every protocol in `protocols`, keyed by `AreaProtocol.name`
    (e.g. `{"P1": ..., "P2": ...}`) — the shape needed to build the
    per-protocol, per-algorithm comparison table/CSV from the report.
    """
    return {protocol.name: filter_by_protocol(labels, protocol) for protocol in protocols}