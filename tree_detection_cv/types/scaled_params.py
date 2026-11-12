"""Pixel parameters of the pipeline for one image of an external dataset."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from .scale_mode import ScaleMode


class ScaledParams(BaseModel):
    """Output of `scale_params`; lengths are multiplied by `length_factor`."""

    model_config = ConfigDict(frozen=True)

    mode: ScaleMode
    length_factor: float  # project GSD / target GSD; 1 in LITERAL mode
    min_distance: int  # Watershed peak_local_max, px
    local_block_size: int  # Watershed local threshold window, px
    slic_n_segments: int  # after EVAL_MAX_SLIC_SEGMENTS
    slic_n_segments_uncapped: int  # keeps the project's superpixel area in m²
    slic_sigma: float  # px
