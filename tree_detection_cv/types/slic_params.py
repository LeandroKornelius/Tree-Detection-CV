"""
Parameters of the SLIC superpixel step (segmentation.superpixels).

Every input is built at the scale of CIELAB L* (0-100), so one `compactness` value means the same
colour/space trade-off for every input. skimage's own per-image rescaling to [0, 1] is compensated
in `segmentation.superpixels.skimage_compactness`.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SlicInput(StrEnum):
    """Feature image the SLIC clusters on."""

    LAB = "lab"
    """CIELAB with L* scaled by `lightness_weight` (1 = plain CIELAB, 0 = chroma a*, b* only)."""

    HSV_CIRCULAR = "hsv_circular"
    """(S cos 2piH, S sin 2piH, w V) x 100: hue without the 0/1 wrap-around, damped by saturation."""

    NDVI = "ndvi"
    """Physical NDVI x `index_scale`, single channel."""

    NDRE = "ndre"
    """Physical NDRE x `index_scale`, single channel."""

    LAB_NDVI = "lab_ndvi"
    """LAB (with `lightness_weight`) stacked with NDVI x `index_scale`."""

    @property
    def required_index(self) -> str | None:
        return {SlicInput.NDVI: "NDVI", SlicInput.NDRE: "NDRE", SlicInput.LAB_NDVI: "NDVI"}.get(self)


PositiveInt = Annotated[int, Field(gt=0)]


class SlicParams(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    input: SlicInput = SlicInput.LAB

    lightness_weight: Annotated[float, Field(ge=0)] = 1.0
    """Multiplies L* (LAB inputs) or V (HSV_CIRCULAR)."""

    target_area: PositiveInt | None = 3_000
    """Desired superpixel size in px. n_segments = vegetated area / target_area, so scenes with
    different vegetated fractions are segmented at the same scale. Takes precedence over n_segments."""

    n_segments: PositiveInt | None = None
    """Fixed number of superpixels; used only when target_area is None."""

    compactness: Annotated[float, Field(gt=0)] = 10.0
    """On the L* scale of the input (see module docstring)."""

    sigma: Annotated[float, Field(ge=0)] = 0.5
    """Gaussian smoothing by normalized convolution inside the mask; skimage receives sigma=0."""

    slic_zero: bool = False
    """SLICO: adaptive compactness per superpixel."""

    min_size_factor: Annotated[float, Field(gt=0, le=1)] = 0.5

    index_scale: Annotated[float, Field(gt=0)] = 100.0
    """Brings NDVI/NDRE ([-1, 1]) to the order of magnitude of L*."""

    @model_validator(mode="after")
    def _check_size(self) -> "SlicParams":
        if self.target_area is None and self.n_segments is None:
            raise ValueError("set target_area or n_segments")
        return self
