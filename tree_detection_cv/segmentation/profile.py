"""
Segmentation with the profile of a dataset (config.DATASET_PROFILES).

Shared by the pipeline and the external evaluation, so both run exactly the same configuration.
"""

from __future__ import annotations

import numpy as np

from .. import config
from ..features.thresholding import ThresholdOverrides
from ..types.pipeline_dataset import PipelineDataset
from ..types.segmentation_profile import SegmentationProfile
from ..types.segmentation_types import SegmentationAlgorithm
from ..types.slic_result import SlicResult
from ..types.threshold_methods import ThresholdMethod
from ..types.watershed_result import WatershedResult
from .slic import segment_slic
from .watershed import segment_watershed


def get_profile(dataset: PipelineDataset | str) -> SegmentationProfile:
    """Profile of `dataset`; accepts any enum or string with the dataset's value."""
    return config.DATASET_PROFILES[PipelineDataset(str(dataset))]


def odd_window(value: float) -> int:
    """Nearest odd window size, at least 3 px."""
    n = max(3, int(round(value)))
    return n if n % 2 else n + 1


def window_overrides(length_factor: float) -> ThresholdOverrides:
    """Config windows of the local threshold methods multiplied by `length_factor`."""
    local, niblack, sauvola = (
        config.THRESHOLD_LOCAL, config.THRESHOLD_NIBLACK, config.THRESHOLD_SAUVOLA
    )
    return {
        ThresholdMethod.LOCAL: local.model_copy(
            update={"block_size": odd_window(local.block_size * length_factor)}
        ),
        ThresholdMethod.NIBLACK: niblack.model_copy(
            update={"window_size": odd_window(niblack.window_size * length_factor)}
        ),
        ThresholdMethod.SAUVOLA: sauvola.model_copy(
            update={"window_size": odd_window(sauvola.window_size * length_factor)}
        ),
    }


def profile_threshold_params(profile: SegmentationProfile) -> ThresholdOverrides:
    """Threshold windows at the profile's GSD; the config values at the project GSD."""
    return window_overrides(config.PROJECT_GSD_M / profile.gsd_m)


def segment_with_profile(
    rgb: np.ndarray,
    algorithm: SegmentationAlgorithm,
    profile: SegmentationProfile,
    index_raster: np.ndarray | None = None,
    normalize: bool = config.VEGETATION_MASK_NORMALIZE,
    threshold_clip: tuple[float, float] | None = config.VEGETATION_MASK_THRESHOLD_CLIP,
) -> WatershedResult | SlicResult:
    """
    Runs `algorithm` with the profile's index, threshold and parameters. `index_raster` holds
    the profile's index when already computed (required for NDVI); RGB indices are computed
    from `rgb` when it is omitted. `normalize` and `threshold_clip` configure the vegetation
    mask (config.VEGETATION_MASK_* by default).
    """
    threshold_params = profile_threshold_params(profile)
    if algorithm is SegmentationAlgorithm.WATERSHED:
        return segment_watershed(
            rgb,
            index_raster,
            threshold_method=profile.watershed.threshold_method,
            min_distance=profile.watershed.min_distance,
            gray_threshold_method=profile.watershed.gray_threshold_method,
            index=profile.index,
            threshold_params=threshold_params,
            normalize=normalize,
            threshold_clip=threshold_clip,
        )
    if algorithm is SegmentationAlgorithm.SLIC:
        return segment_slic(
            rgb,
            index_raster,
            threshold_method=profile.slic.threshold_method,
            n_segments=profile.slic.n_segments,
            compactness=profile.slic.compactness,
            sigma=profile.slic.sigma,
            index=profile.index,
            threshold_params=threshold_params,
            normalize=normalize,
            threshold_clip=threshold_clip,
        )
    raise ValueError(f"Unknown segmentation algorithm: {algorithm}")
