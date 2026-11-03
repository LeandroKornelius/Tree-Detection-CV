"""
Crown filter: classifies the segments of any label image (Watershed or SLIC).

    1. BORDER: segments touching the image edge (excluded from stats and rules)
    2. SMALL:  area < T_min, with T_min from median/MAD of ln(area)
    3. LARGE_CANDIDATE (among the rest): area > T_size [AND shape rule]
       where the shape rule depends on `LargeCriterion`
    4. NORMAL: everything else

`classify_segments` touches only table columns, so it is cheap enough to be
called many times in a k sweep. The image is only modified by `apply_classes`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Annotated

import numpy as np
import pandas as pd
from pydantic import ConfigDict, Field, validate_call

from ..config import (
    CROWN_FILTER_CENTER_TIE_TOL,
    CROWN_FILTER_K_LARGE,
    CROWN_FILTER_K_SMALL,
    CROWN_FILTER_LARGE_CRITERION,
    CROWN_FILTER_MAD_SCALE,
    CROWN_FILTER_MIN_SEGMENTS,
    CROWN_FILTER_N_RAYS,
    CROWN_FILTER_RAY_STEP,
)
from ..types.crown_filter_result import CrownFilterResult
from ..types.large_criterion import LargeCriterion
from ..types.segment_class import SegmentClass
from .descriptors import DESCRIPTOR_COLUMNS, compute_descriptors
from .thresholds import robust_threshold


def classify_segments(
    desc: pd.DataFrame,
    k_small: float = CROWN_FILTER_K_SMALL,
    k_large: float = CROWN_FILTER_K_LARGE,
    criterion: LargeCriterion = CROWN_FILTER_LARGE_CRITERION,
    scale: float = CROWN_FILTER_MAD_SCALE,
    min_segments: int = CROWN_FILTER_MIN_SEGMENTS,
) -> CrownFilterResult:
    """
    Adds a `segment_class` column (string values of `SegmentClass`) to a copy of
    `desc` and returns it with the four thresholds that produced it.

    Statistics are computed per image and only over segments that do not touch
    the border; the large-crown statistics additionally exclude the small ones,
    so removed fragments do not drag the "typical" crown down.
    """
    missing = set(DESCRIPTOR_COLUMNS) - set(desc.columns)
    if missing:
        raise ValueError(f"Descriptor table is missing columns: {sorted(missing)}")
    criterion = LargeCriterion(criterion)

    table = desc.copy()
    area = table["area"].to_numpy(dtype=float)
    cv = table["cv"].to_numpy(dtype=float)
    adherence = table["adherence"].to_numpy(dtype=float)
    border = table["touches_border"].to_numpy(dtype=bool)

    common = dict(scale=scale, min_n=min_segments)

    # Small tail
    pool = ~border
    t_small = robust_threshold(area[pool], k_small, "lower", log_space=True, **common)
    small = pool & t_small.flags(area)

    # Large tail(s), on the remaining segments
    pool2 = pool & ~small
    t_size = robust_threshold(area[pool2], k_large, "upper", log_space=True, **common)
    t_cv = robust_threshold(cv[pool2], k_large, "upper", **common)
    t_adh = robust_threshold(adherence[pool2], k_large, "lower", **common)

    large = t_size.flags(area)
    if criterion in (LargeCriterion.CV, LargeCriterion.CV_AND_ADHERENCE):
        large &= t_cv.flags(cv)
    if criterion in (LargeCriterion.ADHERENCE, LargeCriterion.CV_AND_ADHERENCE):
        large &= t_adh.flags(adherence)
    large &= pool2

    classes = np.full(len(table), SegmentClass.NORMAL.value, dtype=object)
    classes[large] = SegmentClass.LARGE_CANDIDATE.value
    classes[small] = SegmentClass.SMALL.value
    classes[border] = SegmentClass.BORDER.value
    table["segment_class"] = classes

    return CrownFilterResult(
        table=table,
        t_small=t_small,
        t_large_size=t_size,
        t_large_cv=t_cv,
        t_large_adherence=t_adh,
        criterion=criterion,
        k_small=float(k_small),
        k_large=float(k_large),
    )


def apply_classes(
    labels: np.ndarray,
    table: pd.DataFrame,
    remove: Iterable[SegmentClass] = (SegmentClass.SMALL,),
) -> np.ndarray:
    """
    Returns a copy of `labels` with the segments of the given classes set to 0.

    Labels are NOT renumbered, so they keep matching the descriptor table and the
    GT matching. Use `skimage.segmentation.relabel_sequential` only at the very end
    if consecutive ids are needed.
    """
    labels = np.asarray(labels)
    remove_values = {SegmentClass(c).value for c in remove}
    ids = table.index[table["segment_class"].isin(remove_values)].to_numpy(dtype=np.intp)
    lut = np.arange(int(labels.max(initial=0)) + 1, dtype=labels.dtype)
    lut[ids[ids < lut.size]] = 0
    return lut[labels]


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def run_crown_filter(
    labels: np.ndarray,
    k_small: Annotated[float, Field(ge=0)] = CROWN_FILTER_K_SMALL,
    k_large: Annotated[float, Field(ge=0)] = CROWN_FILTER_K_LARGE,
    criterion: LargeCriterion = CROWN_FILTER_LARGE_CRITERION,
    n_rays: Annotated[int, Field(ge=3)] = CROWN_FILTER_N_RAYS,
    step: Annotated[float, Field(gt=0)] = CROWN_FILTER_RAY_STEP,
    tie_tol: Annotated[float, Field(ge=0)] = CROWN_FILTER_CENTER_TIE_TOL,
    scale: Annotated[float, Field(gt=0)] = CROWN_FILTER_MAD_SCALE,
    min_segments: Annotated[int, Field(ge=1)] = CROWN_FILTER_MIN_SEGMENTS,
) -> CrownFilterResult:
    """
    Entry point: `compute_descriptors` followed by `classify_segments`.

    Validated with pydantic (like `segment_watershed`); the inner functions are not,
    because `classify_segments` is called many times inside the k sweep.
    """
    desc = compute_descriptors(labels, n_rays=n_rays, step=step, tie_tol=tie_tol)
    return classify_segments(desc, k_small, k_large, criterion, scale, min_segments)
