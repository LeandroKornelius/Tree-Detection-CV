"""
Scikit-image thresholding algorithms (global, local, or multi-level)
Computes threshold with default values chosen empirically during exploration or with per-call overrides
"""

import numpy as np
from collections.abc import Callable, Mapping
from loguru import logger
from pydantic import ConfigDict, validate_call
from skimage.filters import (
    threshold_isodata,
    threshold_li,
    threshold_local,
    threshold_mean,
    threshold_minimum,
    threshold_multiotsu,
    threshold_niblack,
    threshold_otsu,
    threshold_sauvola,
    threshold_triangle,
    threshold_yen,
)


from .. import config
from ..types.threshold_methods import PARAMS_MODEL, ThresholdMethod, ThresholdParams


THRESHOLD_METHODS: dict[ThresholdMethod, Callable[..., float | np.ndarray]] = {
    ThresholdMethod.ISODATA: threshold_isodata,
    ThresholdMethod.LI: threshold_li,
    ThresholdMethod.LOCAL: threshold_local,
    ThresholdMethod.MEAN: threshold_mean,
    ThresholdMethod.MINIMUM: threshold_minimum,
    ThresholdMethod.MULTIOTSU: threshold_multiotsu,
    ThresholdMethod.NIBLACK: threshold_niblack,
    ThresholdMethod.OTSU: threshold_otsu,
    ThresholdMethod.SAUVOLA: threshold_sauvola,
    ThresholdMethod.TRIANGLE: threshold_triangle,
    ThresholdMethod.YEN: threshold_yen,
}


ThresholdOverrides = Mapping[ThresholdMethod, ThresholdParams]


def default_params() -> dict[ThresholdMethod, ThresholdParams]:
    """Config defaults, read at call time so runtime/test changes to config apply."""
    return {
        ThresholdMethod.LOCAL: config.THRESHOLD_LOCAL,
        ThresholdMethod.NIBLACK: config.THRESHOLD_NIBLACK,
        ThresholdMethod.SAUVOLA: config.THRESHOLD_SAUVOLA,
        ThresholdMethod.MULTIOTSU: config.THRESHOLD_MULTIOTSU,
    }


def _resolve_kwargs(method: ThresholdMethod, overrides: ThresholdOverrides | None) -> dict:
    """Override for `method` if given, else its config default; checks the model matches."""
    expected = PARAMS_MODEL.get(method)
    override = overrides.get(method) if overrides else None

    if expected is None:
        if override is not None:
            raise TypeError(f"'{method.value}' takes no parameters, got {type(override).__name__}")
        return {}

    params = override if override is not None else default_params()[method]
    if not isinstance(params, expected):
        raise TypeError(
            f"'{method.value}' expects {expected.__name__}, got {type(params).__name__}"
        )
    return params.model_dump()


def _run(
    array: np.ndarray,
    method: ThresholdMethod,
    overrides: ThresholdOverrides | None,
) -> float | np.ndarray:
    kwargs = _resolve_kwargs(method, overrides)
    if method is ThresholdMethod.LI and "tolerance" not in kwargs:
        # threshold_li can oscillate forever on large float images; stop at 1e-4 of the range
        array = np.asarray(array, dtype=np.float64)
        span = float(np.nanmax(array) - np.nanmin(array))
        if span > 0:
            kwargs["tolerance"] = span * 1e-4
    result = THRESHOLD_METHODS[method](array, **kwargs)
    if method.is_local or method.is_multilevel:
        return np.asarray(result)
    return float(result)


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def compute_threshold(
    array: np.ndarray,
    method: ThresholdMethod,
    fallback_method: ThresholdMethod,
    overrides: ThresholdOverrides | None = None,
) -> tuple[float | np.ndarray, ThresholdMethod]:
    """
    Computes a global (scalar), multi-level (1-D array) or local (per-pixel array)
    threshold over `array`, falling back to `fallback_method` on numerical failure.

    `overrides` maps a method to a parameter model that replaces its config
    default for this call; it applies to both `method` and `fallback_method`.
    """
    try:
        return _run(array, method, overrides), method
    except (ValueError, RuntimeError) as exc:
        if method == fallback_method:
            raise
        logger.warning(
            f"Threshold method '{method.value}' failed ({exc}); "
            f"falling back to '{fallback_method.value}'."
        )
        return _run(array, fallback_method, overrides), fallback_method
