"""
SLIC segmentation.

Pipeline:

    vegetation mask (features.vegetation_mask, config.SLIC_MASK)
    -> SLIC superpixels restricted to vegetation pixels (segmentation.superpixels, config.SLIC_PARAMS)

`segment_slic` is the corrected pipeline: RGB without per-channel stretch, mask threshold on the
raw index, explicit SLIC input with skimage's per-image rescaling compensated. `segment_slic_legacy`
keeps the TCC1 behaviour verbatim (percentile-stretched RGB and NDVI, Otsu clipped to 0.20-0.60 in
stretched units, skimage defaults) so the TCC1 figures can still be reproduced.
"""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import ConfigDict, Field, validate_call
from skimage.segmentation import slic as skimage_slic

from ..config import (
    NDVI_MASK_MIN_OBJECT_SIZE,
    SLIC_COMPACTNESS,
    SLIC_MASK,
    SLIC_N_SEGMENTS,
    SLIC_NDVI_METHOD,
    SLIC_NDVI_OTSU_CLIP_MAX,
    SLIC_NDVI_OTSU_CLIP_MIN,
    REGISTER_RASTERS,
    SLIC_PARAMS,
    SLIC_SIGMA,
)
from ..data.registration import apply_shift, estimate_shift
from ..features.ndvi_mask import compute_ndvi_mask, ensure_ndvi_float32, normalize_percentile
from ..features.vegetation_mask import compute_vegetation_mask
from ..types.mask_config import MaskConfig
from ..types.slic_params import SlicParams
from ..types.slic_result import SlicResult
from ..types.threshold_methods import ThresholdMethod
from ..types.vegetation_index import VegetationIndex
from .superpixels import build_slic_input, run_slic, to_unit_rgb


def normalize_rgb_percentile(rgb: np.ndarray) -> np.ndarray:
    """Rescales each RGB channel independently to [0, 1] via a 2nd-98th percentile stretch.
    Legacy only: the per-channel stretch changes the colour balance of every image."""
    normalized = np.empty(rgb.shape[:2] + (3,), dtype=np.float32)
    for channel in range(3):
        normalized[..., channel] = normalize_percentile(rgb[..., channel].astype(np.float32))
    return normalized


def apply_mask_rgb(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zeroes out every pixel outside `mask`, keeping only the vegetation region."""
    masked = rgb.copy()
    masked[~mask] = 0
    return masked


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def segment_slic(
    rgb: np.ndarray,
    vegetation: np.ndarray,
    index: VegetationIndex | None = None,
    mask_config: MaskConfig = SLIC_MASK,
    slic_params: SlicParams = SLIC_PARAMS,
    index_rasters: dict[str, np.ndarray] | None = None,
    register: bool = REGISTER_RASTERS,
) -> SlicResult:
    """
    Runs the SLIC segmentation pipeline.

    vegetation    : raw vegetation-index raster for the mask (drone uint8 NDVI is accepted).
    index         : which index `vegetation` holds; overrides mask_config.index when given.
    index_rasters : raw NDVI/NDRE rasters for an index-based SLIC input ({"NDVI": ..., "NDRE": ...});
                    the mask raster is reused when it is the index the input needs.
    register      : align every paired raster onto the RGB first (data.registration).
    """
    if index is not None:
        mask_config = mask_config.model_copy(update={"index": index})

    rasters = dict(index_rasters or {})
    if not mask_config.index.is_rgb_only:
        rasters.setdefault(mask_config.index.value, vegetation)
    physical, registration = {}, {}
    for name, raw in rasters.items():
        band = np.squeeze(ensure_ndvi_float32(raw))
        if register:
            shift = estimate_shift(rgb, band)
            band = apply_shift(band, shift)
            registration[name] = {"dy": shift.dy, "dx": shift.dx, "chosen_by": shift.chosen_by,
                                  "gain": shift.gain}
        physical[name] = band

    mask_input = vegetation if mask_config.index.is_rgb_only else physical[mask_config.index.value]
    veg_mask = compute_vegetation_mask(mask_input, mask_config)

    needed = slic_params.input.required_index
    if needed and needed not in physical:
        raise ValueError(f"SLIC input {slic_params.input.value!r} needs index_rasters[{needed!r}]")
    physical = {needed: physical[needed]} if needed else {}

    rgb_unit = to_unit_rgb(rgb)
    features = build_slic_input(rgb_unit, veg_mask.mask, slic_params, physical)
    sp = run_slic(features, veg_mask.mask, slic_params)

    return SlicResult(
        labels=sp.labels,
        n_segments=sp.n_effective,
        masked_rgb=apply_mask_rgb(rgb_unit, veg_mask.mask),
        vegetation_index=mask_config.index,
        ndvi_mask=veg_mask.mask,
        ndvi_threshold=veg_mask.threshold,
        ndvi_method=veg_mask.method,
        info={**veg_mask.info(), **sp.info(), "mask_config": mask_config.model_dump(mode="json"),
              "slic_params": slic_params.model_dump(mode="json"), "registration": registration},
    )


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def segment_slic_legacy(
    rgb: np.ndarray,
    ndvi: np.ndarray,
    ndvi_method: ThresholdMethod = SLIC_NDVI_METHOD,
    n_segments: Annotated[int, Field(gt=0)] = SLIC_N_SEGMENTS,
    compactness: Annotated[float, Field(gt=0)] = SLIC_COMPACTNESS,
    sigma: Annotated[float, Field(ge=0)] = SLIC_SIGMA,
    min_object_size: Annotated[int, Field(gt=0)] | None = NDVI_MASK_MIN_OBJECT_SIZE,
    index: VegetationIndex = VegetationIndex.NDVI,
) -> SlicResult:
    """TCC1 pipeline, unchanged. Use only to reproduce TCC1 results."""
    ndvi_result = compute_ndvi_mask(
        ndvi,
        method=ndvi_method,
        min_object_size=min_object_size,
        normalize=True,
        threshold_clip=(SLIC_NDVI_OTSU_CLIP_MIN, SLIC_NDVI_OTSU_CLIP_MAX),
        index=index,
    )
    masked_rgb = apply_mask_rgb(normalize_rgb_percentile(rgb), ndvi_result.mask)

    labels = skimage_slic(
        masked_rgb,
        n_segments=n_segments,
        compactness=compactness,
        sigma=sigma,
        mask=ndvi_result.mask,
        start_label=1,
    )

    n_segments_found = len(np.unique(labels[labels > 0]))

    return SlicResult(
        labels=labels,
        n_segments=n_segments_found,
        masked_rgb=masked_rgb,
        vegetation_index=ndvi_result.index,
        ndvi_mask=ndvi_result.mask,
        ndvi_threshold=ndvi_result.threshold,
        ndvi_method=ndvi_result.threshold_method,
        info={"legacy": True},
    )
