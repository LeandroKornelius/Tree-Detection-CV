"""
Configuration of the vegetation mask: index -> threshold -> cleanup.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .threshold_methods import ThresholdMethod
from .vegetation_index import VegetationIndex


class MaskConfig(BaseModel):
    """
    kind="threshold": features.ndvi_mask.compute_ndvi_mask on the RAW index (normalize=False),
                      so `clip` is in index units (NDVI: [-1, 1]). Global or local `method`.
    kind="crown":     features.crown_mask.compute_crown_mask with physical_thresholds(crown_delta).
                      T = 0 is the physical NDVI cut, so it is only defined for NDVI.
    kind="fixed":     index >= fixed_threshold, the same value for every image. Used for the
                      dataset-level threshold (features.vegetation_mask.pooled_threshold): one
                      threshold from the pooled histogram of all images, which does not force a
                      two-class split on images that hold a single class (dense forest).
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["threshold", "crown", "fixed"] = "threshold"
    index: VegetationIndex = VegetationIndex.NDVI
    method: ThresholdMethod = ThresholdMethod.OTSU
    clip: tuple[float, float] | None = None
    min_object_size: int | None = Field(default=500, gt=0)
    """Components at or below this area (px) are removed (same semantics as compute_ndvi_mask)."""
    closing_radius: int = Field(default=0, ge=0)
    crown_delta: float = Field(default=0.05, ge=0)
    crown_window: int = Field(default=151, ge=3)
    fixed_threshold: float | None = None
    """kind='fixed' only, in index units."""
    label: str | None = None
    """Free-text provenance (e.g. 'pooled Otsu over 21 images'); not used in the computation."""

    @model_validator(mode="after")
    def _check(self) -> "MaskConfig":
        if self.kind == "crown" and self.index is not VegetationIndex.NDVI:
            raise ValueError("kind='crown' uses the physical NDVI cut and needs index=NDVI")
        if self.crown_window % 2 == 0:
            raise ValueError("crown_window must be odd")
        if (self.kind == "fixed") != (self.fixed_threshold is not None):
            raise ValueError("fixed_threshold is required by, and only valid for, kind='fixed'")
        return self
