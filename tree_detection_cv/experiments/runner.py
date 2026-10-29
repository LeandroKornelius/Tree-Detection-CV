"""
Experiment runner: (samples x named configurations) -> stages (cached) -> metrics -> one table.

    rows = run_jobs(jobs, cache_root, n_jobs=4)

Jobs run in parallel worker processes (joblib/loky). Each worker opens the same on-disk stage
cache, so a mask or a SLIC result computed for one experiment is reused by the next. Metric
functions are module-level (picklable) and receive the sample, the stage and the config.

`write_manifest` records what was run: hypotheses and decision rule (written BEFORE the results),
every configuration, the samples and their split, registration shifts, library versions, the git
commit and the date.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
import hashlib
import inspect
import json
from pathlib import Path
import platform
import subprocess
import time
from typing import Any

import numpy as np
import pandas as pd

from ..evaluation.unsupervised import mask_metrics, segmentation_metrics
from ..segmentation.slic import apply_mask_rgb
from ..types.vegetation_index import VegetationIndex
from .cache import StageCache
from .config import PipelineConfig, short_hash
from .samples import Sample
from .stages import Stage, StagePipeline

STAGES = ("mask", "superpixels", "fusion")


@dataclass(frozen=True)
class Job:
    sample: Sample
    config_name: str
    config: PipelineConfig
    stage: str = "superpixels"
    split: str = "test"
    extra: dict = field(default_factory=dict)
    """Copied into the result row (e.g. the value of the swept parameter)."""


def run_stage(pipe: StagePipeline, job: Job) -> Stage:
    if job.stage == "mask":
        return pipe.mask(job.sample, job.config.mask)
    if job.stage == "superpixels":
        return pipe.superpixels(job.sample, job.config)
    if job.stage == "fusion":
        return pipe.fusion(job.sample, job.config)
    raise ValueError(f"unknown stage {job.stage!r} (use {STAGES})")


# ── standard metric functions ─────────────────────────────────────────────────

def mask_job_metrics(pipe: StagePipeline, job: Job, stage: Stage) -> dict:
    return mask_metrics(stage.arrays["mask"])


def _ndvi_or_none(sample: Sample) -> np.ndarray | None:
    try:
        return sample.physical_raster(VegetationIndex.NDVI)
    except FileNotFoundError:
        return None


def segmentation_job_metrics(pipe: StagePipeline, job: Job, stage: Stage) -> dict:
    """Reference-free measures on fixed reference spaces (CIELAB of the masked RGB, NDVI)."""
    mask = pipe.mask(job.sample, job.config.mask).arrays["mask"]
    masked = apply_mask_rgb(job.sample.rgb_unit(), mask)
    return segmentation_metrics(masked, stage.arrays["labels"], ndvi=_ndvi_or_none(job.sample))


MetricFn = Callable[[StagePipeline, Job, Stage], dict]


def _flat_info(info: dict) -> dict:
    """Stage info without nested values (they stay in the cache record)."""
    return {k: v for k, v in info.items() if not isinstance(v, (dict, list, tuple))}


def _plain(values: dict) -> dict:
    """numpy scalars -> Python scalars, so the JSON record round-trips with the same types."""
    return {k: (v.item() if isinstance(v, np.generic) else v) for k, v in values.items()}


@lru_cache(maxsize=None)
def _metric_code_hash(metric_fn: MetricFn) -> str:
    """Hash of the metric function and of the evaluation modules it relies on: editing any of them
    invalidates the cached metric rows, so a cached number is always one the current code gives."""
    from ..evaluation import reference, segments, unsupervised

    h = hashlib.sha1()
    for obj in (metric_fn, unsupervised, reference, segments):
        try:
            h.update(inspect.getsource(obj).encode())
        except (OSError, TypeError):
            h.update(repr(obj).encode())
    return h.hexdigest()[:12]


def _metric_key(job: Job, stage: Stage, metric_fn: MetricFn) -> str:
    extra = {k: (v.model_dump(mode="json") if hasattr(v, "model_dump") else v) for k, v in job.extra.items()}
    return short_hash(stage.key, f"{metric_fn.__module__}.{metric_fn.__qualname__}",
                      _metric_code_hash(metric_fn), extra)


def evaluate_job(job: Job, cache_root: str | None, metric_fn: MetricFn) -> dict:
    """Stage (cached) + metrics (cached by stage key, metric code and job extras)."""
    cache = StageCache(cache_root)
    pipe = StagePipeline(cache)
    t0 = time.perf_counter()
    stage = run_stage(pipe, job)
    t1 = time.perf_counter()
    _, metrics = cache.get("metrics", _metric_key(job, stage, metric_fn),
                           lambda: ({}, _plain(metric_fn(pipe, job, stage))))
    return {"image": job.sample.id, "scene": job.sample.scene_type, "split": job.split,
            "config": job.config_name, "stage": job.stage, "key": stage.key, **job.extra,
            **_flat_info(stage.info), **metrics,
            "stage_s": round(t1 - t0, 3), "metrics_s": round(time.perf_counter() - t1, 3)}


def run_jobs(jobs: list[Job], cache_root: str | Path | None, metric_fn: MetricFn,
             n_jobs: int = 1, desc: str = "") -> pd.DataFrame:
    """Evaluates every job; n_jobs > 1 uses worker processes, 1 runs inline (easier to debug)."""
    root = None if cache_root is None else str(cache_root)
    if n_jobs == 1:
        from tqdm import tqdm
        rows = [evaluate_job(j, root, metric_fn) for j in tqdm(jobs, desc=desc or "jobs")]
    else:
        from joblib import Parallel, delayed
        rows = Parallel(n_jobs=n_jobs, backend="loky", verbose=5)(
            delayed(evaluate_job)(j, root, metric_fn) for j in jobs)
    return pd.DataFrame(rows)


# ── manifest ──────────────────────────────────────────────────────────────────

def _versions() -> dict:
    import scipy
    import skimage

    out = {"python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
           "scikit-image": skimage.__version__, "pandas": pd.__version__}
    try:
        from ..config import PROJ_ROOT
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJ_ROOT, capture_output=True,
                                text=True, timeout=5)
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=PROJ_ROOT, capture_output=True,
                               text=True, timeout=5)
        out["git_commit"] = commit.stdout.strip() or None
        out["git_dirty"] = bool(dirty.stdout.strip())
    except Exception:  # noqa: BLE001 - provenance is best effort
        out["git_commit"] = None
    return out


def write_manifest(out_dir: Path, name: str, hypotheses: list[str], decision_rule: str,
                   configs: dict[str, PipelineConfig], samples: list[Sample], split: dict[str, str],
                   extra: dict[str, Any] | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": name,
        "date": datetime.now().astimezone().isoformat(timespec="seconds"),
        "hypotheses": hypotheses,
        "decision_rule": decision_rule,
        "configs": {k: v.model_dump(mode="json") for k, v in configs.items()},
        "samples": [{"id": s.id, "scene": s.scene_type, "split": split.get(s.id),
                     "shifts": [list(x) for x in s.shifts]} for s in samples],
        "versions": _versions(),
        **(extra or {}),
    }
    path = out_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return path
