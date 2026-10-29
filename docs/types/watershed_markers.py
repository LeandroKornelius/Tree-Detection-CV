"""
How the watershed markers (one seed per crown) are placed.

    DISTANCE        peaks of the distance transform of the vegetation mask, at least
                    `min_distance` px apart (the original pipeline).
    DISTANCE_SOLID  h-maxima of the smoothed distance transform of the *solid* crown shape
                    (mask closed and with holes filled). Two peaks stay separate seeds only
                    if the waist between them is more than `h` px narrower than the peaks.
    BRIGHTNESS      h-maxima of the smoothed grayscale inside the solid shape: crown tops are
                    brighter than the gaps between crowns. For dense canopy, where the mask is
                    one continuous block and its shape says nothing about individual crowns.

With DISTANCE_SOLID and BRIGHTNESS the flooding also runs over the solid shape and the labels are
then cut back to the vegetation mask, so a lace-like mask does not break a crown into pieces that
no marker reaches.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class WatershedMarkers(StrEnum):
    DISTANCE = "distance"
    DISTANCE_SOLID = "distance_solid"
    BRIGHTNESS = "brightness"


class _SolidShape(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    closing_radius: int = Field(7, ge=0, description="Disk radius (px) closing the mask.")
    max_hole_area: int = Field(5_000, ge=0, description="Holes up to this area (px) are filled.")


class SolidDistanceMarkerParams(_SolidShape):
    sigma: float = Field(3.0, ge=0, description="Gaussian smoothing of the distance map (px).")
    h: float = Field(10.0, gt=0, description="Minimum peak-to-waist depth (px) for two seeds.")


class BrightnessMarkerParams(_SolidShape):
    sigma: float = Field(8.0, ge=0, description="Gaussian smoothing of the grayscale (px).")
    h: float = Field(0.03, gt=0, description="Minimum peak-to-gap brightness drop (gray, 0-1).")


MarkerParams = SolidDistanceMarkerParams | BrightnessMarkerParams

PARAMS_BY_MARKERS: dict[WatershedMarkers, type[MarkerParams]] = {
    WatershedMarkers.DISTANCE_SOLID: SolidDistanceMarkerParams,
    WatershedMarkers.BRIGHTNESS: BrightnessMarkerParams,
}
