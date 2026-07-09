"""
Named pixel-area bounds for filtering segmentation candidates.

Both segmentation techniques compared in the TCC produce segments of wildly
varying size; a candidate is only plausibly a single tree crown if its area
falls within some [min_area, max_area] range. `AreaProtocol` names such a
range so both algorithms can be filtered with the exact same presets and
compared side by side in the report (matches the P1-P4 protocols explored
in notebooks/pipeline.ipynb).
"""

from pydantic import BaseModel, ConfigDict, model_validator


class AreaProtocol(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    min_area: int
    max_area: int

    @model_validator(mode="after")
    def _check_bounds(self) -> "AreaProtocol":
        if self.min_area < 0:
            raise ValueError(f"min_area must be non-negative, got {self.min_area}")
        if self.max_area <= self.min_area:
            raise ValueError(
                f"max_area ({self.max_area}) must be greater than min_area ({self.min_area})"
            )
        return self


DEFAULT_AREA_PROTOCOLS: tuple[AreaProtocol, ...] = (
    AreaProtocol(name="P1", description="conservador", min_area=1_000, max_area=30_000),
    AreaProtocol(name="P2", description="padrao", min_area=2_000, max_area=80_000),
    AreaProtocol(name="P3", description="liberal", min_area=1_500, max_area=150_000),
    AreaProtocol(name="P4", description="restrito", min_area=3_500, max_area=50_000),
)