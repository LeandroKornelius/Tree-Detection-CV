"""
Superpixel fusion applied to the SLIC output.

    result = merge_segments(slic.masked_rgb, slic.labels, FusionMethod.BOUNDARY)

The background (label 0) never takes part in the merging and the output labels are 1..n.
Default parameters come from `config.FUSION_PARAMS`.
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
    RagThresholdParams,
)
from ._regions import n_segments, sequential, validate_inputs
from .boundary import merge_boundary
from .constrained import merge_constrained
from .maxcov import merge_maxcov
from .rag_threshold import merge_rag_threshold

__all__ = ["default_params", "merge_segments", "resolve_params"]


def default_params(method: FusionMethod) -> FusionParams:
    """Parameters of `method` in config.FUSION_PARAMS, or the model defaults."""
    method = FusionMethod(method)
    return FUSION_PARAMS.get(method, PARAMS_BY_METHOD[method]())


def resolve_params(
    method: FusionMethod | str, params: FusionParams | dict | None = None
) -> FusionParams:
    """Returns the defaults (None), the defaults updated by a dict, or the given model."""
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
    """Merges the superpixels in `labels` using the colours of `rgb` (normally masked_rgb)."""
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
