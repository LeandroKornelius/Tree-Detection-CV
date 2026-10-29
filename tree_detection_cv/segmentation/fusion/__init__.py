"""
Superpixel fusion (region merging) applied to the SLIC output.

Single entry point:

    from tree_detection_cv.segmentation.fusion import merge_segments
    from tree_detection_cv.types.fusion import BoundaryParams, FusionMethod

    result = merge_segments(slic.masked_rgb, slic.labels, FusionMethod.BOUNDARY,
                            BoundaryParams(valley_threshold=2.0, valley_sigma=3.0))
    result.labels      # 0 = background, 1..n = merged segments

Every method:
    * keeps the background (label 0) out of the adjacency graph and at 0 in the output;
    * returns sequential labels 1..n;
    * is deterministic. RAG_THRESHOLD, CONSTRAINED and BOUNDARY do not depend on the label
      numbering (the last two up to exact ties in the priority queue); MAXCOV breaks ties by
      label order, so a renumbering can change which of two equally good regions is kept.

Defaults come from `config.FUSION_PARAMS`; see `types.fusion` for what each parameter means.
"""

from __future__ import annotations

import time

import numpy as np

from ...config import FUSION_PARAMS
from ...types.fusion import (
    PARAMS_BY_METHOD,
    BoundaryParams,
    ConstrainedParams,
    FusionMethod,
    FusionParams,
    FusionResult,
    MaxCovParams,
    PersistenceParams,
    RagThresholdParams,
)
from ._regions import n_segments, sequential, validate_inputs
from .boundary import merge_boundary
from .constrained import merge_constrained
from .maxcov import merge_maxcov
from .persistence import merge_persistence
from .rag_threshold import merge_rag_threshold

__all__ = ["default_params", "merge_segments", "resolve_params"]


def default_params(method: FusionMethod) -> FusionParams:
    """Defaults of `method` from config.FUSION_PARAMS (or the model defaults)."""
    method = FusionMethod(method)
    return FUSION_PARAMS.get(method, PARAMS_BY_METHOD[method]())


def resolve_params(
    method: FusionMethod | str, params: FusionParams | dict | None = None
) -> FusionParams:
    """
    Parameter model for `method`: the defaults (None), the defaults updated by a dict of
    overrides (validated: unknown keys or bad values raise ValidationError), or a model, which
    must be the one of `method` (TypeError otherwise).
    """
    method = FusionMethod(method)
    model = PARAMS_BY_METHOD[method]
    if params is None:
        return default_params(method)
    if isinstance(params, dict):
        return model.model_validate({**default_params(method).model_dump(), **params})
    if not isinstance(params, model):
        raise TypeError(f"{method.value} expects {model.__name__}, got {type(params).__name__}")
    return params


def merge_segments(
    rgb: np.ndarray,
    labels: np.ndarray,
    method: FusionMethod | str = FusionMethod.BOUNDARY,
    params: FusionParams | dict | None = None,
) -> FusionResult:
    """
    Merges the superpixels in `labels` (0 = background) using the colours of `rgb`.

    rgb: (H, W, 3) image the colours are read from, normally `SlicResult.masked_rgb`
        (float in [0, 1]; uint8 / 0-255 also accepted).
    params: the parameter model of `method`, a dict of overrides on its defaults, or None for
        the defaults.
    """
    method = FusionMethod(method)
    validate_inputs(rgb, labels)
    params = resolve_params(method, params)

    start = time.perf_counter()
    info: dict = {}
    if method is FusionMethod.NONE:
        out = sequential(labels)
    elif method is FusionMethod.RAG_THRESHOLD:
        assert isinstance(params, RagThresholdParams)
        out = merge_rag_threshold(rgb, labels, **params.model_dump())
    elif method is FusionMethod.CONSTRAINED:
        assert isinstance(params, ConstrainedParams)
        out = merge_constrained(rgb, labels, **params.model_dump())
    elif method is FusionMethod.BOUNDARY:
        assert isinstance(params, BoundaryParams)
        out = merge_boundary(rgb, labels, **params.model_dump())
    elif method is FusionMethod.MAXCOV:
        assert isinstance(params, MaxCovParams)
        out, info = merge_maxcov(rgb, labels, **params.model_dump())
    elif method is FusionMethod.PERSISTENCE:
        assert isinstance(params, PersistenceParams)
        out = merge_persistence(rgb, labels, **params.model_dump())
    else:  # pragma: no cover - guarded by FusionMethod
        raise ValueError(method)
    elapsed = time.perf_counter() - start

    return FusionResult(
        labels=out,
        method=method,
        params=params.model_dump(),
        n_input=n_segments(labels),
        n_output=n_segments(out),
        elapsed_s=round(elapsed, 4),
        info=info,
    )
