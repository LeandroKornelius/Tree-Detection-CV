"""
Threshold methoda and per-method parameter models.
"""

from enum import Enum
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field


def _require_odd(v: int) -> int:
    if v % 2 == 0:
        raise ValueError(f"must be odd, got {v}")
    return v


OddWindow = Annotated[int, Field(ge=3), AfterValidator(_require_odd)]


class ThresholdMethod(str, Enum):
    ISODATA = "Isodata"
    LI = "Li"
    LOCAL = "Local"
    MEAN = "Mean"
    MINIMUM = "Minimum"
    MULTIOTSU = "Multiotsu"
    NIBLACK = "Niblack"
    OTSU = "Otsu"
    SAUVOLA = "Sauvola"
    TRIANGLE = "Triangle"
    YEN = "Yen"

    @property
    def is_local(self) -> bool:
        return self in {ThresholdMethod.LOCAL, ThresholdMethod.NIBLACK, ThresholdMethod.SAUVOLA}

    @property
    def is_multilevel(self) -> bool:
        return self is ThresholdMethod.MULTIOTSU


class _Params(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class LocalParams(_Params):
    block_size: OddWindow
    method: Literal["gaussian", "mean", "median", "generic"] = "gaussian"
    offset: float = 0.0


class NiblackParams(_Params):
    window_size: OddWindow = 15
    k: float = 0.2


class SauvolaParams(_Params):
    window_size: OddWindow = 15
    k: float = 0.2
    r: float | None = None


class MultiotsuParams(_Params):
    classes: int = Field(default=3, ge=2)
    nbins: int = Field(default=256, ge=2)


ThresholdParams = LocalParams | NiblackParams | SauvolaParams | MultiotsuParams


# Maps ThresholdMethod to which parameter model it takes
PARAMS_MODEL: dict[ThresholdMethod, type[_Params]] = {
    ThresholdMethod.LOCAL: LocalParams,
    ThresholdMethod.NIBLACK: NiblackParams,
    ThresholdMethod.SAUVOLA: SauvolaParams,
    ThresholdMethod.MULTIOTSU: MultiotsuParams,
}