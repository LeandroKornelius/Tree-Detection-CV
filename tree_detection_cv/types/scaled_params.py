"""Pixel parameters of the pipeline rescaled to another ground sampling distance."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from .area_protocol import AreaProtocol
from .threshold_methods import ThresholdMethod, ThresholdParams


class ScaledParams(BaseModel):
    """
    Output of `scale_params`. Lengths are multiplied by `length_factor`
    (= project GSD / target GSD) and areas by its square.
    """

    model_config = ConfigDict(frozen=True)

    length_factor: float
    min_distance: int  # Watershed peak_local_max, px
    min_object_size: int  # NDVI-mask noise blobs, px²
    slic_n_segments: int  # keeps the project's superpixel area in m²
    threshold_params: dict[ThresholdMethod, ThresholdParams]  # rescaled windows
    protocols: tuple[AreaProtocol, ...]  # P1..P4 bounds in px² of the target image
