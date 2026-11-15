"""
Runs the pipeline on one image for the evaluation, through its existing entry points:
`segment_with_profile` for the segmentation and the starshaper sequence of pipeline.py
(`remove_small_segments` -> `run_crown_filter` -> `split_large_segments` -> `apply_classes`)
for the starshaper stage.
"""

from __future__ import annotations

import numpy as np

from ..features.vegetation_index import resolve_index_raster
from ..features.vegetation_mask import compute_vegetation_mask
from ..postprocessing.area_filter import remove_small_segments
from ..postprocessing.crown_filter import apply_classes, run_crown_filter
from ..postprocessing.split import split_large_segments
from ..segmentation.profile import get_profile, profile_threshold_params, segment_with_profile
from ..types.large_criterion import LargeCriterion
from ..types.pipeline_dataset import PipelineDataset
from ..types.segment_class import SegmentClass
from ..types.segmentation_profile import CrownFilterProfile, SegmentationProfile
from ..types.segmentation_types import SegmentationAlgorithm
from ..types.slic_result import SlicResult
from ..types.threshold_methods import ThresholdMethod
from ..types.vegetation_index import VegetationIndex
from ..types.watershed_result import WatershedResult

KEEP = "profile"  # make_profile: keep the profile's value of a parameter that None disables


def make_profile(
    dataset: PipelineDataset,
    index: VegetationIndex | None = None,
    watershed_threshold: ThresholdMethod | None = None,
    min_distance: int | None = None,
    gray_threshold_method: ThresholdMethod | None | str = KEEP,
    slic_threshold: ThresholdMethod | None = None,
    n_segments: int | None = None,
    compactness: float | None = None,
    sigma: float | None = None,
    min_area: int | None | str = KEEP,
    k_small: float | None = None,
    k_large: float | None = None,
    criterion: LargeCriterion | None = None,
    min_segments: int | None = None,
) -> SegmentationProfile:
    """
    Profile of `dataset` (config.DATASET_PROFILES) with the given parameters replaced; every
    parameter left as None keeps the profile's value. `gray_threshold_method` and `min_area`
    (area cut of the starshaper) accept None to disable them, so their default is KEEP.
    """
    profile = get_profile(dataset)
    watershed = {"threshold_method": watershed_threshold, "min_distance": min_distance}
    slic = {
        "threshold_method": slic_threshold, "n_segments": n_segments,
        "compactness": compactness, "sigma": sigma,
    }
    watershed = {key: value for key, value in watershed.items() if value is not None}
    if gray_threshold_method != KEEP:
        watershed["gray_threshold_method"] = gray_threshold_method
    slic = {key: value for key, value in slic.items() if value is not None}
    crown_filter = {
        "k_small": k_small, "k_large": k_large, "criterion": criterion,
        "min_segments": min_segments,
    }
    crown_filter = {key: value for key, value in crown_filter.items() if value is not None}
    if min_area != KEEP:
        crown_filter["min_area"] = min_area
    # Rebuilt through the constructors so the new values are validated
    return SegmentationProfile(
        index=index or profile.index,
        gsd_m=profile.gsd_m,
        watershed=type(profile.watershed)(**{**profile.watershed.model_dump(), **watershed}),
        slic=type(profile.slic)(**{**profile.slic.model_dump(), **slic}),
        crown_filter=CrownFilterProfile(**{**profile.crown_filter.model_dump(), **crown_filter}),
    )


def threshold_method_of(profile: SegmentationProfile, algorithm: SegmentationAlgorithm) -> ThresholdMethod:
    """Threshold method of the vegetation mask `algorithm` segments."""
    if algorithm is SegmentationAlgorithm.WATERSHED:
        return profile.watershed.threshold_method
    return profile.slic.threshold_method


def vegetation_mask(
    rgb: np.ndarray,
    algorithm: SegmentationAlgorithm,
    profile: SegmentationProfile,
    normalize: bool,
    threshold_clip: tuple[float, float] | None,
) -> np.ndarray:
    """The vegetation mask `algorithm` builds before segmenting, with the same calls and arguments."""
    index_raster = resolve_index_raster(rgb, None, profile.index)
    return compute_vegetation_mask(
        index_raster,
        method=threshold_method_of(profile, algorithm),
        normalize=normalize,
        threshold_clip=threshold_clip,
        index=profile.index,
        threshold_params=profile_threshold_params(profile),
    ).mask


def segment(
    rgb: np.ndarray,
    algorithm: SegmentationAlgorithm,
    profile: SegmentationProfile,
    normalize: bool,
    threshold_clip: tuple[float, float] | None,
) -> WatershedResult | SlicResult:
    return segment_with_profile(
        rgb, algorithm, profile, None, normalize=normalize, threshold_clip=threshold_clip
    )


def starshaper_labels(
    result: WatershedResult | SlicResult, crown_filter: CrownFilterProfile
) -> np.ndarray:
    """
    Labels after the starshaper, as in pipeline.py: segments below `min_area` removed, then
    LARGE_CANDIDATE split and SMALL removed by the crown filter.
    """
    labels = result.labels
    if crown_filter.min_area is not None:
        labels = remove_small_segments(labels, crown_filter.min_area)
        if not labels.any():
            return labels
    surface = result.surface if isinstance(result, WatershedResult) else None
    crown = run_crown_filter(
        labels,
        k_small=crown_filter.k_small,
        k_large=crown_filter.k_large,
        criterion=crown_filter.criterion,
        min_segments=crown_filter.min_segments,
    )
    split_labels, _ = split_large_segments(labels, crown, surface=surface)
    return apply_classes(split_labels, crown.table, remove=(SegmentClass.SMALL,))
