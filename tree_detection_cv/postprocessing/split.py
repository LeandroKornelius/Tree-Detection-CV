"""
"Split" version of the filter: re-seeds each LARGE_CANDIDATE segment.

Inside a flagged segment, the peaks of its own EDT are taken as h-maxima: a peak
counts only if it rises at least h above the saddle that separates it from a
higher one. Two fused crowns have a waist, so the EDT dips between them (deep
saddle); a single elongated crown has an almost flat EDT ridge (no deep saddle).
With >= 2 peaks the segment is re-flooded by watershed restricted to it; otherwise
it is left untouched (a large single crown is not forced apart).

Plain `peak_local_max` with a min_distance was tried first and split single
elongated crowns, because small bumps along the EDT ridge become local maxima.
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
import pandas as pd
from pydantic import ConfigDict, Field, validate_call
from scipy import ndimage as ndi
from skimage.morphology import h_maxima
from skimage.segmentation import watershed

from ..config import CROWN_SPLIT_MIN_PEAK_FRAC, CROWN_SPLIT_MIN_PROMINENCE_FRAC
from ..types.crown_filter_result import CrownFilterResult
from ..types.segment_class import SegmentClass


def typical_radius(result: CrownFilterResult) -> float:
    """
    Radius (px) of a disc with the image's typical crown area: sqrt(exp(m_a)/π),
    with m_a the median ln(area) of the non-border, non-small segments.
    NaN when that statistic does not exist.
    """
    center = result.t_large_size.center
    return float(np.sqrt(np.exp(center) / np.pi)) if np.isfinite(center) else float("nan")


def split_segment(
    seg: np.ndarray,
    prominence: float,
    min_peak_radius: float = 0.0,
    surface: np.ndarray | None = None,
) -> np.ndarray:
    """
    Label image of the crop: 0 outside `seg`, 1..n for the parts.

    Markers are the h-maxima of the EDT with h = `prominence` (px), keeping only
    those whose EDT >= `min_peak_radius` (thin protrusions do not become crowns).
    A plateau of maxima is one connected component, hence one marker.
    `surface` defaults to -EDT; pass the crop of -gray to stay consistent with the
    main Watershed. `seg` should be padded so the crop edge counts as background.
    """
    edt = ndi.distance_transform_edt(seg)
    peaks, n = ndi.label(h_maxima(edt, prominence) & seg)
    if n >= 2 and min_peak_radius > 0:
        heights = ndi.maximum(edt, peaks, index=np.arange(1, n + 1))
        keep = np.flatnonzero(np.asarray(heights) >= min_peak_radius) + 1
        peaks = np.where(np.isin(peaks, keep), peaks, 0)
        peaks, n = ndi.label(peaks > 0)
    if n < 2:
        return seg.astype(np.int32)
    return watershed(-edt if surface is None else surface, peaks, mask=seg)


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def split_large_segments(
    labels: np.ndarray,
    result: CrownFilterResult,
    prominence_frac: Annotated[float, Field(gt=0)] = CROWN_SPLIT_MIN_PROMINENCE_FRAC,
    min_peak_frac: Annotated[float, Field(ge=0)] = CROWN_SPLIT_MIN_PEAK_FRAC,
    surface: np.ndarray | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """
    Returns (new_labels, report). Each split segment keeps its original id for the
    first part; extra parts get new ids from labels.max() + 1. `report` has one row
    per candidate: label, n_parts, new_labels.

    h = prominence_frac · r_typ and min_peak_radius = min_peak_frac · r_typ, so both
    scale with the image's typical crown size (no fixed pixel values).
    Descriptors of the new parts are not in `result.table`; recompute them if needed.
    """
    labels = np.asarray(labels)
    out = labels.copy()
    report_cols = ["label", "n_parts", "new_labels"]
    r_typ = typical_radius(result)
    if not np.isfinite(r_typ):
        return out, pd.DataFrame(columns=report_cols)

    h = prominence_frac * r_typ
    min_peak = min_peak_frac * r_typ
    slices = ndi.find_objects(labels)
    next_id = int(labels.max()) + 1
    cands = result.table.index[result.table["segment_class"] == SegmentClass.LARGE_CANDIDATE.value]

    rows = []
    for lab in cands:
        sl = slices[lab - 1]
        if sl is None:
            continue
        seg = np.pad(labels[sl] == lab, 1)
        surf = None if surface is None else np.pad(surface[sl], 1, mode="edge")
        parts = split_segment(seg, h, min_peak, surf)[1:-1, 1:-1]
        n_parts = int(parts.max())
        new_ids = []
        region = out[sl]  # view: writes go to `out`
        for p in range(2, n_parts + 1):
            region[parts == p] = next_id
            new_ids.append(next_id)
            next_id += 1
        rows.append((int(lab), n_parts, new_ids))
    return out, pd.DataFrame(rows, columns=report_cols)
