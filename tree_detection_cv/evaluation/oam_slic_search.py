"""
Search of the SLIC parameters on OAM-TCD, in two stages.

    1. mask       threshold method x vegetation index on the 50 search images, ranked by the
                  pixel IoU of the mask against the tree + canopy foreground (pooled)
    2. superpixel n_segments x compactness x sigma with the best mask, on the first images of
                  the search list, ranked by the recall of the tree instances

The SLIC mask does not depend on n_segments, compactness or sigma, so stage 1 is exact for any
SLIC parameters; splitting the stages is what keeps the 2048 x 2048 images affordable.
Segments with most of their area in canopy regions are ignored in the instance recall, and the
precision of the instances is not measurable (the tree annotation is not exhaustive).
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd

from .. import config
from ..types.eval_image import EvalImage
from ..types.threshold_methods import ThresholdMethod
from ..types.vegetation_index import VegetationIndex
from .detection_metrics import drop_ignored_segments, pixel_counts, pixel_scores
from .external_data import load_oam_tcd
from .oam_mask_search import foreground_mask
from .slic_parameter_search import SLIC_SEARCH_COMPACTNESS, SLIC_SEARCH_SIGMA, run_slic
from .watershed_parameter_search import (
    EMPTY_MASK_MESSAGE,
    RGB_INDICES,
    SEARCH_METHODS,
    crown_mask_share,
    score_labels,
    summarize_grid,
)

OAM_SLIC_N_SEGMENTS = (500, 1000, 2000, 4000, 6000)
OAM_SLIC_COMPACTNESS = SLIC_SEARCH_COMPACTNESS
OAM_SLIC_SIGMA = SLIC_SEARCH_SIGMA
OAM_SLIC_PARAM_IMAGES = 10

# Stage 1 only needs the mask that `segment_slic` builds; one superpixel keeps SLIC cheap
MASK_ONLY_N_SEGMENTS = 1

MASK_COLUMNS = ["index", "method"]
SLIC_PARAM_COLUMNS = ["n_segments", "compactness", "sigma"]


def _failure(exc: ValueError) -> str:
    return "mascara_vazia" if EMPTY_MASK_MESSAGE in str(exc) else f"erro: {exc}"[:200]


# Stage 1: mask


def evaluate_slic_mask(item: EvalImage, index: VegetationIndex, method: ThresholdMethod) -> dict:
    """Pixel counts of the SLIC mask on one image; an empty mask counts as finding nothing."""
    row = {"image_id": item.image_id, "group": item.group, "index": index.value,
           "method": method.value}
    start = perf_counter()
    try:
        result = run_slic(item.rgb, index, method, MASK_ONLY_N_SEGMENTS, config.SLIC_COMPACTNESS, 0.0)
        mask, status = result.mask, "ok"
        row["method_used"] = result.threshold_method.value
    except ValueError as exc:
        mask, status = np.zeros(item.rgb.shape[:2], dtype=bool), _failure(exc)
        row["method_used"] = None
    return row | pixel_counts(mask, foreground_mask(item)) | {
        "mask_fraction": float(mask.mean()),
        "status": status,
        "seconds": perf_counter() - start,
    }


def _mask_worker(image_id: str, group: str, indices: Sequence[str], methods: Sequence[str]) -> list[dict]:
    item = load_oam_tcd(image_id, group)
    return [
        evaluate_slic_mask(item, VegetationIndex(index), ThresholdMethod(method))
        for index in indices
        for method in methods
    ]


def run_slic_mask_grid(
    images: pd.DataFrame,
    indices: Sequence[VegetationIndex] = RGB_INDICES,
    methods: Sequence[ThresholdMethod] = SEARCH_METHODS,
    workers: int = 6,
) -> pd.DataFrame:
    """One row per image x mask; the images run in parallel."""
    job = ([i.value for i in indices], [m.value for m in methods])
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_mask_worker, str(image_id), str(biome), *job)
            for image_id, biome in zip(images["image_id"], images["biome_name"])
        ]
        for future in as_completed(futures):
            rows += future.result()
    return pd.DataFrame(rows).sort_values(["image_id", *MASK_COLUMNS]).reset_index(drop=True)


def summarize_slic_mask_grid(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per mask, best pooled pixel IoU first."""
    summary = rows.groupby(MASK_COLUMNS).agg(
        n_images=("image_id", "nunique"),
        pixel_tp=("pixel_tp", "sum"),
        pixel_fp=("pixel_fp", "sum"),
        pixel_fn=("pixel_fn", "sum"),
        mask_fraction=("mask_fraction", "mean"),
        n_images_failed=("status", lambda s: int((s != "ok").sum())),
    ).reset_index()
    scores = [pixel_scores(*counts) for counts in
              zip(summary["pixel_tp"], summary["pixel_fp"], summary["pixel_fn"])]
    summary["pixel_iou"] = [s["iou"] for s in scores]
    summary["pixel_f1"] = [s["f1"] for s in scores]
    summary["pixel_precision"] = summary["pixel_tp"] / (summary["pixel_tp"] + summary["pixel_fp"])
    summary["pixel_recall"] = summary["pixel_tp"] / (summary["pixel_tp"] + summary["pixel_fn"])
    return summary.sort_values("pixel_iou", ascending=False).reset_index(drop=True)


# Stage 2: superpixel parameters


def evaluate_oam_slic_config(
    item: EvalImage,
    index: VegetationIndex,
    method: ThresholdMethod,
    n_segments: int,
    compactness: float,
    sigma: float,
    canopy_ignore_frac: float = config.EVAL_CANOPY_IGNORE_FRAC,
) -> dict:
    """Recall counts of the tree instances for one SLIC configuration on one image."""
    row = {"image_id": item.image_id, "group": item.group, "index": index.value,
           "method": method.value, "n_segments": n_segments, "compactness": compactness,
           "sigma": sigma}
    start = perf_counter()
    try:
        result = run_slic(item.rgb, index, method, n_segments, compactness, sigma)
        labels, status = result.labels, "ok"
        row |= {"method_used": result.threshold_method.value,
                "mask_fraction": float(result.mask.mean()),
                "crown_pixels_in_mask": crown_mask_share(result.mask, item.gt)}
    except ValueError as exc:
        labels, status = np.zeros(item.rgb.shape[:2], dtype=np.int32), _failure(exc)
        row |= {"method_used": None, "mask_fraction": 0.0, "crown_pixels_in_mask": 0.0}
    evaluated = drop_ignored_segments(labels, item.gt.ignore_mask, canopy_ignore_frac)
    scores = score_labels(evaluated, item.gt)
    scores["n_segments_found"] = scores.pop("n_segments")
    return row | scores | {"status": status, "seconds": perf_counter() - start}


def _slic_worker(image_id: str, group: str, index: str, method: str, grid: list[tuple]) -> list[dict]:
    item = load_oam_tcd(image_id, group)
    return [
        evaluate_oam_slic_config(item, VegetationIndex(index), ThresholdMethod(method), *params)
        for params in grid
    ]


def run_oam_slic_grid(
    images: pd.DataFrame,
    index: VegetationIndex,
    method: ThresholdMethod,
    n_segments: Sequence[int] = OAM_SLIC_N_SEGMENTS,
    compactness: Sequence[float] = OAM_SLIC_COMPACTNESS,
    sigma: Sequence[float] = OAM_SLIC_SIGMA,
    workers: int = 6,
) -> pd.DataFrame:
    """One row per image x SLIC configuration, with the mask fixed; images run in parallel."""
    grid = list(product(n_segments, compactness, sigma))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_slic_worker, str(image_id), str(biome), index.value, method.value, grid)
            for image_id, biome in zip(images["image_id"], images["biome_name"])
        ]
        for future in as_completed(futures):
            rows += future.result()
    return pd.DataFrame(rows).sort_values(["image_id", *SLIC_PARAM_COLUMNS]).reset_index(drop=True)


def summarize_oam_slic_grid(rows: pd.DataFrame) -> pd.DataFrame:
    """Same ranking as the NEON searches; `n_references` are the tree instances."""
    return summarize_grid(rows, MASK_COLUMNS + SLIC_PARAM_COLUMNS, segments_column="n_segments_found")
