"""
Cached stage chain for experiments: vegetation mask -> superpixels -> fusion.

Each call returns a `Stage` (cache key, arrays, info). Results are reused across experiments: E4
(fusion) reads the superpixels E3 already computed for the same configuration. The stages call the
same functions as segmentation.slic.segment_slic, so an experiment and the pipeline agree.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from ..features.vegetation_mask import compute_vegetation_mask
from ..segmentation.fusion import merge_segments, resolve_params
from ..segmentation.slic import apply_mask_rgb
from ..segmentation.superpixels import build_slic_input, run_slic
from ..types.vegetation_index import VegetationIndex
from .cache import StageCache
from .config import MaskConfig, PipelineConfig, fusion_key, mask_key, superpixels_key
from .samples import Sample


@dataclass(frozen=True)
class Stage:
    key: str
    arrays: dict[str, np.ndarray]
    info: dict[str, Any]


class StagePipeline:
    def __init__(self, cache: StageCache | None = None) -> None:
        self.cache = cache or StageCache(None)

    def mask(self, sample: Sample, cfg: MaskConfig) -> Stage:
        key = mask_key(sample.cache_id, cfg)

        def compute():
            vm = compute_vegetation_mask(sample.vegetation_index(cfg.index), cfg)
            return {"mask": vm.mask}, vm.info()

        arrays, info = self.cache.get("mask", key, compute)
        return Stage(key, arrays, info)

    def superpixels(self, sample: Sample, cfg: PipelineConfig) -> Stage:
        m = self.mask(sample, cfg.mask)
        key = superpixels_key(m.key, cfg.slic)

        def compute():
            raw_rgb = sample.load_rgb()
            mask = m.arrays["mask"]
            needed = cfg.slic.input.required_index
            indices = {needed: sample.vegetation_index(VegetationIndex(needed), raw_rgb)} if needed else {}
            features = build_slic_input(sample.rgb_unit(), mask, cfg.slic, indices)
            r = run_slic(features, mask, cfg.slic)
            return {"labels": r.labels}, r.info()

        arrays, info = self.cache.get("superpixels", key, compute)
        return Stage(key, arrays, {**m.info, **info})

    def fusion(self, sample: Sample, cfg: PipelineConfig) -> Stage:
        """Merges the cached superpixels; colours from the masked RGB in [0, 1] (as segment_slic)."""
        sp = self.superpixels(sample, cfg)
        key = fusion_key(sp.key, cfg.fusion)

        def compute():
            mask = self.mask(sample, cfg.mask).arrays["mask"]
            masked = apply_mask_rgb(sample.rgb_unit(), mask)
            params = resolve_params(cfg.fusion.method, cfg.fusion.params)
            r = merge_segments(masked, sp.arrays["labels"], cfg.fusion.method, params)
            info = {"method": r.method.value, "params": r.params, "n_input": r.n_input,
                    "n_output": r.n_output, "fusion_elapsed_s": r.elapsed_s,
                    **{f"fusion_{k}": v for k, v in r.info.items()}}
            return {"labels": r.labels}, info

        arrays, info = self.cache.get("fusion", key, compute)
        return Stage(key, arrays, {**sp.info, **info})
