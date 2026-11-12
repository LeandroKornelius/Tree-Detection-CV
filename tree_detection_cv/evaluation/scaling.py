"""
Pipeline pixel parameters for another image resolution.

Lengths are multiplied by f = PROJECT_GSD_M / gsd. SLIC keeps the project's superpixel ground
area, limited by EVAL_MAX_SLIC_SEGMENTS. The crown filter is not converted: its thresholds are
per-image statistics, and its parameters stay at the config values.
"""

from __future__ import annotations

from .. import config
from ..segmentation.profile import odd_window, window_overrides
from ..types.scale_mode import ScaleMode
from ..types.scaled_params import ScaledParams


def scale_params(
    mode: ScaleMode,
    image_shape: tuple[int, int],
    gsd_m: float = config.EXTERNAL_GSD_M,
    project_gsd_m: float = config.PROJECT_GSD_M,
    max_slic_segments: int = config.EVAL_MAX_SLIC_SEGMENTS,
) -> ScaledParams:
    """Parameters of one image; LITERAL returns the config values, within the SLIC limit too."""
    if mode is ScaleMode.LITERAL:
        n_segments = config.SLIC_N_SEGMENTS
        return ScaledParams(
            mode=mode,
            length_factor=1.0,
            min_distance=config.WATERSHED_MIN_DISTANCE,
            local_block_size=config.THRESHOLD_LOCAL.block_size,
            slic_n_segments=min(n_segments, max_slic_segments),
            slic_n_segments_uncapped=n_segments,
            slic_sigma=config.SLIC_SIGMA,
        )

    f = project_gsd_m / gsd_m
    superpixel_px = config.PROJECT_IMAGE_SIDE_PX**2 / config.SLIC_N_SEGMENTS * f**2
    n_segments = max(1, int(round(image_shape[0] * image_shape[1] / superpixel_px)))
    return ScaledParams(
        mode=mode,
        length_factor=f,
        min_distance=max(1, int(round(config.WATERSHED_MIN_DISTANCE * f))),
        local_block_size=odd_window(config.THRESHOLD_LOCAL.block_size * f),
        slic_n_segments=min(n_segments, max_slic_segments),
        slic_n_segments_uncapped=n_segments,
        slic_sigma=config.SLIC_SIGMA * f,
    )


def threshold_overrides(params: ScaledParams) -> dict:
    """Overrides of `compute_vegetation_mask` for the threshold methods with a pixel window."""
    return dict(window_overrides(params.length_factor))
