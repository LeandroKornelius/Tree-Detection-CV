"""
Types of the superpixel-fusion (region-merging) step.

Every method has its own frozen parameter model, so a configuration can be logged, compared and
reproduced as a plain dict (`params.model_dump()`). `FusionResult` is what every method returns.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Annotated, Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field


class FusionMethod(StrEnum):
    """Superpixel-fusion methods available after SLIC."""

    NONE = "none"
    """No fusion: the SLIC labels are returned unchanged (baseline)."""

    RAG_THRESHOLD = "rag_threshold"
    """Connected components of the adjacency graph after cutting edges with colour distance
    >= threshold. Transitive and without an area limit: kept as a documented baseline."""

    CONSTRAINED = "constrained"
    """Hierarchical merging, most similar pair first, vetoed by area, heterogeneity and,
    optionally, loss of convexity."""

    BOUNDARY = "boundary"
    """Hierarchical merging driven by the shadow valley along the shared boundary."""

    MAXCOV = "maxcov"
    """Set Maximum Coverage merging (Yang et al., 2024), asymptotic version."""

    PERSISTENCE = "persistence"

Positive = Annotated[float, Field(gt=0)]
NonNegative = Annotated[float, Field(ge=0)]
Fraction = Annotated[float, Field(ge=0, le=1)]


class _Params(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class NoFusionParams(_Params):
    """The baseline has no parameters."""


class RagThresholdParams(_Params):
    color_threshold: Positive = 10.0
    """Edges whose CIELAB mean-colour distance is >= this value are cut."""


class ConstrainedParams(_Params):
    color_threshold: Positive = 10.0
    """Merging stops when the most similar adjacent pair is at least this far apart
    (CIELAB, after `lightness_weight` is applied to L*)."""

    lightness_weight: NonNegative = 0.5
    """Multiplies L* before every colour computation. < 1 reduces the sunlit/shaded split
    inside one crown; 0 keeps chroma (a*, b*) only."""

    max_std: Positive | None = None
    """Absolute veto: mean per-channel std of the union. None disables it (recommended: the
    canopy texture alone already gives single superpixels a high std)."""

    max_std_increase: NonNegative | None = 3.0
    """Relative veto: std of the union minus the larger std of the two parts."""

    max_area: Annotated[int, Field(gt=0)] | None = 250_000
    """Largest plausible crown, in pixels. Not the upper bound of an area protocol."""

    solidity_min_area: Annotated[int, Field(ge=0)] | None = None
    """When set, pairs whose two parts are both at least this large are also vetoed if the
    solidity of the union drops by more than `solidity_max_drop`. None disables the veto."""

    solidity_max_drop: Fraction = 0.05


class BoundaryParams(_Params):
    valley_threshold: float = 2.0
    """Merging continues while the valley is below this value (L* units). The valley is
    min(mean L* of each side) - mean L* along the shared boundary; > 0 means a darker strip."""

    valley_sigma: NonNegative = 3.0
    """Gaussian sigma (px) applied to L* before measuring valleys: removes leaf-scale gaps and
    keeps crown-scale shadows."""

    color_threshold: Positive = 25.0
    """Loose colour veto (CIELAB with `lightness_weight`), e.g. crown against leftover soil."""

    lightness_weight: NonNegative = 0.5
    max_std_increase: NonNegative | None = None
    max_area: Annotated[int, Field(gt=0)] | None = 250_000


class MaxCovParams(_Params):
    eps_max: Positive = 40.0
    """Largest colour tolerance (Euclidean distance of mean RGB in 0-255)."""

    eps_step: Positive = 1.0
    """Step of the asymptotic schedule eps = step, 2*step, ..., eps_max (Algorithm 2)."""

    max_layer_size: Annotated[int, Field(gt=0)] = 20_000
    """Guard against the combinatorial growth of the virtual-merging layers. When reached, the
    layer is cut and the round is counted in `FusionResult.info["truncated_rounds"]`."""

    max_area: Annotated[int, Field(gt=0)] | None = None
    """Not part of the original method; None keeps it faithful to the paper."""

class PersistenceParams(_Params):
    persistence: NonNegative = 4.0
    """Two components stay separate only if both peaks rise at least this much (L*) above the
    pass between them; lower = fewer merges."""
    valley_sigma: NonNegative = 3.0
    """Gaussian smoothing (px) of L*, applied inside the vegetation mask only."""
    color_threshold: Positive | None = None
    """Optional veto: no merge when the CIELAB mean-colour distance is >= this value."""
    lightness_weight: NonNegative = 0.5
    """Weight of L* in the colour distance of the veto."""
    max_area: Annotated[int, Field(gt=0)] | None = 250_000
    """No merge whose union exceeds this many pixels."""

FusionParams = (
    NoFusionParams | RagThresholdParams | ConstrainedParams | BoundaryParams | MaxCovParams
    | PersistenceParams
)
PARAMS_BY_METHOD: dict[FusionMethod, type[_Params]] = {
    FusionMethod.NONE: NoFusionParams,
    FusionMethod.RAG_THRESHOLD: RagThresholdParams,
    FusionMethod.CONSTRAINED: ConstrainedParams,
    FusionMethod.BOUNDARY: BoundaryParams,
    FusionMethod.MAXCOV: MaxCovParams,
    FusionMethod.PERSISTENCE: PersistenceParams,
}


@dataclass
class FusionResult:
    """Output of one fusion run."""

    labels: np.ndarray
    """Label image: 0 = background (outside the vegetation mask), 1..n_output = segments."""

    method: FusionMethod
    params: dict[str, Any]
    n_input: int
    n_output: int
    elapsed_s: float
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def n_merges(self) -> int:
        return self.n_input - self.n_output
