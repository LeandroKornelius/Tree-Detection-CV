"""Fusion methods, their parameters and the result type."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Annotated, Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class FusionMethod(StrEnum):
    """Fusion methods applied to the SLIC output."""

    NONE = "none"  # SLIC labels unchanged
    RAG_THRESHOLD = "rag_threshold"  # colour threshold on the adjacency graph
    CONSTRAINED = "constrained"  # hierarchical merging with vetoes
    BOUNDARY = "boundary"  # hierarchical merging by shadow valley
    MAXCOV = "maxcov"  # Yang et al. (2024)


Positive = Annotated[float, Field(gt=0)]
NonNegative = Annotated[float, Field(ge=0)]
Fraction = Annotated[float, Field(ge=0, le=1)]


class _Params(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class NoFusionParams(_Params):
    pass


class RagThresholdParams(_Params):
    color_threshold: Positive = 10.0  # CIELAB distance; edges at or above it are cut


class ConstrainedParams(_Params):
    color_threshold: Positive = 10.0  # stop when the closest pair is this far apart (CIELAB)
    lightness_weight: NonNegative = 0.5  # scales L*; < 1 softens sunlit/shaded differences
    max_std: Positive | None = None  # veto: std of the union above this value
    max_std_increase: NonNegative | None = 3.0  # veto: std grows more than this when merging
    max_area: Annotated[int, Field(gt=0)] | None = 250_000  # veto: union larger than this (px)
    # Optional veto: when both parts have at least `solidity_min_area` px, reject the merge if
    # the solidity of the union drops by more than `solidity_max_drop`.
    solidity_min_area: Annotated[int, Field(ge=0)] | None = None
    solidity_max_drop: Fraction = 0.05


class BoundaryParams(_Params):
    valley_threshold: float = 2.0  # merge while the valley is below this (L* units)
    valley_sigma: NonNegative = 3.0  # Gaussian smoothing of L* before measuring valleys (px)
    color_threshold: Positive = 25.0  # loose colour veto (CIELAB)
    lightness_weight: NonNegative = 0.5
    max_std_increase: NonNegative | None = None
    max_area: Annotated[int, Field(gt=0)] | None = 250_000


class MaxCovParams(_Params):
    eps_max: Positive = 40.0  # largest colour tolerance (mean RGB distance, 0-255)
    eps_step: Positive = 1.0  # tolerance step: eps = step, 2*step, ..., eps_max
    max_layer_size: Annotated[int, Field(gt=0)] = 20_000  # caps candidate regions per layer
    max_area: Annotated[int, Field(gt=0)] | None = None  # not in the paper; None = faithful


FusionParams = (
    NoFusionParams | RagThresholdParams | ConstrainedParams | BoundaryParams | MaxCovParams
)

PARAMS_BY_METHOD: dict[FusionMethod, type[_Params]] = {
    FusionMethod.NONE: NoFusionParams,
    FusionMethod.RAG_THRESHOLD: RagThresholdParams,
    FusionMethod.CONSTRAINED: ConstrainedParams,
    FusionMethod.BOUNDARY: BoundaryParams,
    FusionMethod.MAXCOV: MaxCovParams,
}


@dataclass
class FusionResult:
    """Output of one fusion run. `labels`: 0 = background, 1..n_output = segments."""

    labels: np.ndarray

    method: FusionMethod
    params: dict[str, Any]
    n_input: int
    n_output: int
    elapsed_s: float
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def n_merges(self) -> int:
        return self.n_input - self.n_output
