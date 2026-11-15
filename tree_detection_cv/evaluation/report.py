"""Output files of one evaluation run (reports/<run_name>/<dataset>/<algorithm>/<stage>/)."""

from __future__ import annotations

from collections.abc import Sequence
import json
import math
from pathlib import Path
import shutil

from loguru import logger
import numpy as np
import pandas as pd

from ..types.image_match import ImageMatch
from .metrics import image_row, match_rows, summarize, sweep_iou


def prepare_output_dir(run_dir: Path, overwrite: bool | None) -> Path:
    """
    Creates `run_dir`. When it already exists: `overwrite=None` asks on the terminal/notebook,
    True replaces it and False refuses. Refusing raises FileExistsError.
    """
    if run_dir.exists():
        if overwrite is None:
            answer = input(f"'{run_dir}' already exists. Overwrite it? [y/N] ")
            overwrite = answer.strip().lower() in ("y", "yes", "s", "sim")
        if not overwrite:
            raise FileExistsError(f"'{run_dir}' already exists and was not overwritten.")
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)  # tolerates another process creating it meanwhile
    return run_dir


def _jsonable(value):
    """Plain JSON types; NaN becomes null."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, content: dict) -> None:
    path.write_text(json.dumps(_jsonable(content), indent=2, ensure_ascii=False))


def write_instance_outputs(
    out_dir: Path,
    matches: Sequence[ImageMatch],
    iou_threshold: float,
    sweep_thresholds: Sequence[float],
    config: dict,
    extra_summary: dict | None = None,
) -> dict:
    """
    Writes matches.csv, per_image.csv, summary.json and sweep_iou.csv of one algorithm and
    stage; returns the same content as {"matches", "per_image", "summary", "sweep"}.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if not matches:
        logger.warning(f"No image evaluated for {out_dir}; only summary.json is written.")
        summary = {"config": config, "instancia": None, **(extra_summary or {})}
        write_json(out_dir / "summary.json", summary)
        return {"matches": None, "per_image": None, "summary": summary, "sweep": None}

    matches_table = pd.concat([match_rows(m, iou_threshold) for m in matches], ignore_index=True)
    per_image = pd.DataFrame([image_row(m, iou_threshold) for m in matches])
    sweep = sweep_iou(matches, sweep_thresholds)
    summary = {"config": config, "instancia": summarize(per_image), **(extra_summary or {})}

    matches_table.to_csv(out_dir / "matches.csv", index=False)
    per_image.to_csv(out_dir / "per_image.csv", index=False)
    sweep.to_csv(out_dir / "sweep_iou.csv", index=False)
    write_json(out_dir / "summary.json", summary)
    return {"matches": matches_table, "per_image": per_image, "summary": summary, "sweep": sweep}
