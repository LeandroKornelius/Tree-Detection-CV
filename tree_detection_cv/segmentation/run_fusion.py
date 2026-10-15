"""
Batch run of SLIC + superpixel fusion over the dataset, with outputs for later comparison.

Usage:
    python -m tree_detection_cv.segmentation.run_fusion run --method boundary
    python -m tree_detection_cv.segmentation.run_fusion run --method constrained \
        --tag constrained_c15 --param color_threshold=15
    python -m tree_detection_cv.segmentation.run_fusion run --method none
    python -m tree_detection_cv.segmentation.run_fusion compare

Outputs (reports/fusion/<tag>/):
    <image>_labels.png     uint16 label image (0 = background)
    <image>_segments.csv   one row per segment (area, shape, colour, area protocols)
    <image>_panel.png      inspection figure (with --panels)
    summary.csv            one row per image: indicators + reference metrics when available
    params.json            method, parameters and SLIC settings of the run
and reports/fusion/summary_all.csv, which accumulates every tag (a re-run replaces its rows).

Reference metrics: when a YOLO label file exists next to the RGB image (<split>/labels/<name>.txt),
the candidates of the reference protocol are matched against those boxes.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Annotated

import cv2
from loguru import logger
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydantic import BaseModel
import rasterio
from tqdm import tqdm
import typer

from ..config import (
    AREA_PROTOCOLS,
    DATASET_DIR,
    FUSION_REPORTS_DIR,
    REFERENCE_PROTOCOL,
    SLIC_COMPACTNESS,
    SLIC_N_SEGMENTS,
    SLIC_SIGMA,
)
from ..data.dataset import find_paired_record, get_dataset
from ..evaluation import (
    evaluate_against_boxes,
    filter_by_area,
    load_yolo_boxes,
    segment_table,
    summary_indicators,
)
from ..types.fusion import FusionMethod, FusionResult
from ..types.image_record import ImageRecord
from ..types.image_types import ImageTypeEnum
from ..types.slic_result import SlicResult
from ..visualization.fusion import fusion_panel
from .fusion import merge_segments, resolve_params
from .slic import segment_slic

app = typer.Typer()


# ── I/O ───────────────────────────────────────────────────────────────────────


def record_path(record: ImageRecord, dataset_dir: Path = DATASET_DIR) -> Path:
    """
    Path of a record, following the layout used by data.dataset. `file_image_type` may be the
    enum or its string value (pydantic models with use_enum_values store the string).
    """
    return (
        dataset_dir
        / ImageTypeEnum(record.file_image_type).value
        / record.file_split
        / "images"
        / f"{record.file_name}{record.file_type}"
    )


def read_raster(path: Path) -> np.ndarray:
    """(H, W) for single-band files, (H, W, 3) RGB for colour ones."""
    if path.suffix.lower() in {".jpg", ".jpeg", ".png"}:
        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(path)
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB) if image.ndim == 3 else image
    with rasterio.open(path) as src:
        data = src.read()
    return data[0] if data.shape[0] == 1 else np.moveaxis(data[:3], 0, -1)


def yolo_path(record: ImageRecord, dataset_dir: Path = DATASET_DIR) -> Path:
    return record_path(record, dataset_dir).parent.parent / "labels" / f"{record.file_name}.txt"


def _parse_overrides(items: list[str]) -> dict:
    """['color_threshold=15', 'max_std=null'] -> {'color_threshold': 15, 'max_std': None}."""
    out = {}
    for item in items:
        key, _, raw = item.partition("=")
        if not key or not _:
            raise typer.BadParameter(f"--param expects key=value, got '{item}'")
        try:
            out[key.strip()] = json.loads(raw)
        except json.JSONDecodeError:
            out[key.strip()] = raw
    return out


def _update_summary_all(rows: pd.DataFrame, tag: str) -> Path:
    path = FUSION_REPORTS_DIR / "summary_all.csv"
    if path.exists():
        old = pd.read_csv(path)
        old = old[~((old["tag"] == tag) & old["image"].isin(rows["image"]))]
        rows = pd.concat([old, rows], ignore_index=True)
    rows.to_csv(path, index=False)
    return path


# ── Library functions (also used by the notebook) ─────────────────────────────


def load_records(
    manifest_only: bool = True, scene: str | None = None, limit: int | None = None
) -> list[ImageRecord]:
    """RGB records of the dataset (by default only the manifest), optionally of one scene."""
    records = list(get_dataset(ImageTypeEnum.RGB, manifest_only=manifest_only))
    if scene is not None:
        records = [r for r in records if getattr(r, "scene_type", None) == scene]
    return records[:limit] if limit else records


def prepare(record: ImageRecord, cache: dict | None = None) -> tuple[np.ndarray, SlicResult]:
    """Reads RGB + paired NDVI and runs SLIC. With `cache`, each image is segmented only once."""
    if cache is not None and record.file_name in cache:
        return cache[record.file_name]
    rgb = read_raster(record_path(record))
    ndvi = read_raster(record_path(find_paired_record(record, ImageTypeEnum.NDVI)))
    out = (rgb, segment_slic(rgb, ndvi))
    if cache is not None:
        cache[record.file_name] = out
    return out


def run_fusion(
    records: list[ImageRecord],
    method: FusionMethod | str = FusionMethod.BOUNDARY,
    params: BaseModel | dict | None = None,
    tag: str | None = None,
    protocol: str = REFERENCE_PROTOCOL,
    panels: bool = True,
    keep_figures: bool = False,
    iou_min: float = 0.5,
    cache: dict | None = None,
) -> tuple[pd.DataFrame, dict[str, FusionResult]]:
    """
    Runs SLIC + one fusion configuration on `records` and writes reports/fusion/<tag>/:
    labels, per-segment tables, panels, summary.csv and params.json; it also updates
    reports/fusion/summary_all.csv. Returns the summary (one row per image) and the results.

    keep_figures=True leaves the panels open, so a notebook shows them at the end of the cell.
    """
    method = FusionMethod(method)
    params = resolve_params(method, params)
    tag = tag or method.value
    if protocol not in AREA_PROTOCOLS:
        raise ValueError(f"Unknown protocol {protocol}; options: {list(AREA_PROTOCOLS)}")
    out_dir = FUSION_REPORTS_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "params.json").write_text(
        json.dumps(
            {
                "tag": tag,
                "method": method.value,
                "params": params.model_dump(),
                "slic": {
                    "n_segments": SLIC_N_SEGMENTS,
                    "compactness": SLIC_COMPACTNESS,
                    "sigma": SLIC_SIGMA,
                },
                "protocol": protocol,
                "date": datetime.now().astimezone().isoformat(timespec="seconds"),
            },
            indent=2,
        )
    )
    logger.info(f"tag={tag} method={method.value} params={params.model_dump()}")

    rows, results = [], {}
    lo, hi = AREA_PROTOCOLS[protocol]
    for record in tqdm(records, desc=tag):
        rgb, slic = prepare(record, cache)
        result = merge_segments(slic.masked_rgb, slic.labels, method, params)
        results[record.file_name] = result

        table = segment_table(result.labels, slic.masked_rgb)
        table.to_csv(out_dir / f"{record.file_name}_segments.csv", index=False)
        cv2.imwrite(
            str(out_dir / f"{record.file_name}_labels.png"), result.labels.astype(np.uint16)
        )

        row = {
            "tag": tag,
            "method": method.value,
            "image": record.file_name,
            "scene": getattr(record, "scene_type", None),
            "n_slic": result.n_input,
            "n_merges": result.n_merges,
            "time_s": result.elapsed_s,
            **summary_indicators(table, getattr(params, "max_area", None)),
            **{f"info_{k}": v for k, v in result.info.items()},
        }
        boxes_file = yolo_path(record)
        if boxes_file.exists():
            boxes = load_yolo_boxes(boxes_file, *rgb.shape[:2])
            candidates = filter_by_area(result.labels, lo, hi)
            row |= {
                f"ref_{k}": v
                for k, v in evaluate_against_boxes(candidates, boxes, iou_min).items()
            }
        rows.append(row)

        if panels:
            fig = fusion_panel(
                slic.masked_rgb,
                slic.labels,
                result,
                table,
                (protocol, (lo, hi)),
                title=f"{tag} | {record.file_name} | {row['scene']}",
            )
            fig.savefig(out_dir / f"{record.file_name}_panel.png", dpi=100, bbox_inches="tight")
            if not keep_figures:
                plt.close(fig)

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "summary.csv", index=False)
    all_path = _update_summary_all(summary, tag)
    logger.success(f"{len(summary)} images -> {out_dir} (also in {all_path.name})")
    return summary, results


def load_labels(tag: str, image: str) -> np.ndarray | None:
    """Labels saved by a previous run of `tag` for `image`, or None."""
    path = FUSION_REPORTS_DIR / tag / f"{image}_labels.png"
    if not path.exists():
        return None
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.int64)


COMPARISON_COLUMNS = [
    "n_segments",
    "n_merges",
    "area_max",
    "n_at_area_cap",
    "solidity_weighted",
    "pct_area_irregular",
    f"candidates_{REFERENCE_PROTOCOL}",
    "ref_precision",
    "ref_recall",
    "ref_f1",
    "ref_mean_matched_iou",
    "ref_segments_per_box",
    "ref_boxes_per_segment",
    "time_s",
]


def comparison_table(by_scene: bool = True, tags: list[str] | None = None) -> pd.DataFrame:
    """Mean of the main indicators per tag (and per scene) from summary_all.csv."""
    path = FUSION_REPORTS_DIR / "summary_all.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run a fusion first.")
    table = pd.read_csv(path)
    if tags is not None:
        table = table[table["tag"].isin(tags)]
    keys = ["tag", "scene"] if by_scene and "scene" in table else ["tag"]
    columns = [c for c in COMPARISON_COLUMNS if c in table and table[c].notna().any()]
    return table.groupby(keys)[columns].mean().round(3)


# ── Commands ──────────────────────────────────────────────────────────────────


@app.command()
def run(
    method: Annotated[FusionMethod, typer.Option(help="Fusion method.")] = FusionMethod.BOUNDARY,
    tag: Annotated[str | None, typer.Option(help="Output folder name; default = method.")] = None,
    param: Annotated[
        list[str] | None, typer.Option("--param", help="Override, key=value (repeatable).")
    ] = None,
    protocol: Annotated[
        str, typer.Option(help="Area protocol for candidates.")
    ] = REFERENCE_PROTOCOL,
    scene: Annotated[str | None, typer.Option(help="Only this scene type.")] = None,
    limit: Annotated[int | None, typer.Option(help="At most this many images.")] = None,
    manifest_only: Annotated[bool, typer.Option(help="Only images of the manifest.")] = True,
    panels: Annotated[bool, typer.Option(help="Save an inspection panel per image.")] = True,
    iou_min: Annotated[float, typer.Option(help="IoU for a match against YOLO boxes.")] = 0.5,
) -> None:
    """Runs SLIC + the fusion method on every image and saves labels, tables and panels."""
    if protocol not in AREA_PROTOCOLS:
        raise typer.BadParameter(f"Unknown protocol {protocol}; options: {list(AREA_PROTOCOLS)}")
    run_fusion(
        load_records(manifest_only, scene, limit),
        method,
        _parse_overrides(param or []),
        tag=tag,
        protocol=protocol,
        panels=panels,
        iou_min=iou_min,
    )


@app.command()
def compare(
    by_scene: Annotated[bool, typer.Option(help="Break down by scene type.")] = True,
) -> None:
    """Mean of every indicator per tag (and per scene); writes reports/fusion/comparison.csv."""
    try:
        summary = comparison_table(by_scene)
    except FileNotFoundError as error:
        raise typer.BadParameter(str(error)) from error
    out = FUSION_REPORTS_DIR / "comparison.csv"
    summary.to_csv(out)
    logger.info(f"\n{summary.to_string()}")
    logger.success(f"Saved {out}")


if __name__ == "__main__":
    app()