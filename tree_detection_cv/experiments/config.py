"""
Experiment configuration: one frozen model per stage, plus stable cache keys.

Every experimental choice lives in a `PipelineConfig`; no stage reads module globals. The key of a
stage hashes the key of the previous stage, so changing the mask invalidates the superpixels and
the fusion, while changing only the fusion reuses the cached mask and superpixels.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..types.fusion import PARAMS_BY_METHOD, FusionMethod
from ..types.mask_config import MaskConfig
from ..types.slic_params import SlicParams

__all__ = ["FusionConfig", "MaskConfig", "PipelineConfig", "fusion_key", "mask_key", "superpixels_key"]

# Bump when a stage's code changes in a way that changes its output: old cache entries are ignored.
STAGE_VERSION = {"mask": 1, "superpixels": 1, "fusion": 2}  # fusion 2: boundary border fix


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FusionConfig(_Frozen):
    method: FusionMethod = FusionMethod.NONE
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check(self) -> "FusionConfig":
        PARAMS_BY_METHOD[self.method](**self.params)  # unknown/invalid params fail here, not mid-run
        return self


class PipelineConfig(_Frozen):
    mask: MaskConfig = MaskConfig()
    slic: SlicParams = SlicParams()
    fusion: FusionConfig = FusionConfig()

    def with_(self, **changes: Any) -> "PipelineConfig":
        """Copy with whole stages replaced: cfg.with_(slic=cfg.slic.model_copy(update={"sigma": 1}))."""
        return self.model_copy(update=changes)


def _canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def short_hash(*parts: Any) -> str:
    """12-hex SHA-1 of a canonical JSON representation."""
    return hashlib.sha1(_canonical(parts).encode()).hexdigest()[:12]


def mask_key(sample_id: str, cfg: MaskConfig) -> str:
    return short_hash("mask", STAGE_VERSION["mask"], sample_id, cfg.model_dump(mode="json"))


def superpixels_key(mask_key_: str, cfg: SlicParams) -> str:
    return short_hash("superpixels", STAGE_VERSION["superpixels"], mask_key_, cfg.model_dump(mode="json"))


def fusion_key(superpixels_key_: str, cfg: FusionConfig) -> str:
    """Hashes the RESOLVED parameters (config.FUSION_PARAMS defaults + overrides), so changing a
    default in config invalidates the cached fusions that relied on it."""
    from ..segmentation.fusion import resolve_params  # local: fusion imports config

    resolved = resolve_params(cfg.method, cfg.params).model_dump(mode="json")
    return short_hash("fusion", STAGE_VERSION["fusion"], superpixels_key_, cfg.method.value, resolved)
