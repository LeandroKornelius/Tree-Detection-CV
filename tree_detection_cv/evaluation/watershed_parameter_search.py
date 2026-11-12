"""
Grid search of the Watershed parameters (min_distance x threshold method x vegetation index)
on NEON images, scored against the field-delineated polygons.

The annotation is partial, so a segment over an undelineated tree is not a false positive:
configurations are ranked by recall and best IoU, never by precision or F1.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter

import numpy as np
import pandas as pd

from .. import config
from ..features.vegetation_index import RGB_INDEX_FUNCTIONS
from ..segmentation.watershed import segment_watershed
from ..types.eval_image import EvalImage
from ..types.ground_truth import GroundTruth
from ..types.scale_mode import ScaleMode
from ..types.threshold_methods import ThresholdMethod
from ..types.vegetation_index import VegetationIndex
from ..types.watershed_result import WatershedResult
from .detection_metrics import best_iou_per_reference, coverage_fractions
from .external_data import load_neon, neon_items
from .matching import hungarian_match, overlap_matrix
from .scaling import scale_params, threshold_overrides

RGB_INDICES = tuple(index for index in VegetationIndex if index.is_rgb_only)
SEARCH_METHODS = tuple(ThresholdMethod)
SEARCH_MIN_DISTANCES = tuple(range(10, 151, 10))
SEARCH_IMAGES_PER_SITE = 25

CONFIG_COLUMNS = ["index", "method", "min_distance"]
RANKING_COLUMNS = ["recall_04", "recall_05", "mean_best_iou"]
EMPTY_MASK_MESSAGE = "mask is empty"


def select_images(n_per_site: int = SEARCH_IMAGES_PER_SITE) -> pd.DataFrame:
    """
    The plots with the most delineated crowns of each site (ties by name): with about one
    crown per plot, this is what gives the recall of a few images any resolution at all.
    """
    items, _ = neon_items()
    rows = [
        {"plot": plot, "site": site, "n_crowns": len(load_neon(plot, site).gt)}
        for plot, site in items
    ]
    table = pd.DataFrame(rows).sort_values(
        ["site", "n_crowns", "plot"], ascending=[True, False, True]
    )
    return table.groupby("site").head(n_per_site).reset_index(drop=True)


def run_watershed(
    rgb: np.ndarray, index: VegetationIndex, method: ThresholdMethod, min_distance: int
) -> WatershedResult:
    """The package's Watershed; threshold windows converted to the 10 cm of the external image."""
    return segment_watershed(
        rgb,
        RGB_INDEX_FUNCTIONS[index](rgb),
        threshold_method=method,
        min_distance=min_distance,
        index=index,
        threshold_params=threshold_overrides(scale_params(ScaleMode.RESCALED, rgb.shape[:2])),
    )


def crown_mask_share(mask: np.ndarray, gt: GroundTruth) -> float:
    """Share of the reference crown pixels inside the vegetation mask."""
    inside = sum(int(mask[c.bbox[0]:c.bbox[2], c.bbox[1]:c.bbox[3]][c.mask].sum()) for c in gt.crowns)
    total = sum(crown.area for crown in gt.crowns)
    return inside / total if total else float("nan")


def score_labels(
    labels: np.ndarray,
    gt: GroundTruth,
    coverage_frac: float = config.EVAL_COVERAGE_FRAC,
) -> dict:
    """Counts of one image, to be pooled over the images of a configuration."""
    overlap = overlap_matrix(labels, gt)
    iou = overlap.iou
    rows, cols = hungarian_match(iou)
    matched = iou[rows, cols]
    over, _ = coverage_fractions(overlap, coverage_frac)
    return {
        "n_references": len(gt),
        "n_segments": int(overlap.segment_ids.size),
        "tp_04": int((matched > 0.4).sum()),
        "tp_05": int((matched > 0.5).sum()),
        "sum_best_iou": float(best_iou_per_reference(overlap).sum()),
        "over_segmented_fraction": over,
    }


def evaluate_config(
    item: EvalImage, index: VegetationIndex, method: ThresholdMethod, min_distance: int
) -> dict:
    """One row: a configuration on one image; a failure counts as finding no crown."""
    row = {
        "image_id": item.image_id,
        "group": item.group,
        "index": index.value,
        "method": method.value,
        "min_distance": min_distance,
    }
    start = perf_counter()
    empty = np.zeros(item.rgb.shape[:2], dtype=np.int32)
    try:
        result = run_watershed(item.rgb, index, method, min_distance)
        labels, status = result.labels, "ok"
        row |= {
            "method_used": result.threshold_method.value,
            "mask_fraction": float(result.mask.mean()),
            "crown_pixels_in_mask": crown_mask_share(result.mask, item.gt),
        }
    except ValueError as exc:
        status = "mascara_vazia" if EMPTY_MASK_MESSAGE in str(exc) else f"erro: {exc}"[:200]
        labels = empty
        row |= {
            "method_used": None,
            "mask_fraction": 0.0,
            "crown_pixels_in_mask": 0.0,
        }
    return row | score_labels(labels, item.gt) | {
        "status": status,
        "seconds": perf_counter() - start,
    }


def _image_worker(
    plot: str,
    site: str,
    indices: Sequence[str],
    methods: Sequence[str],
    min_distances: Sequence[int],
) -> list[dict]:
    item = load_neon(plot, site)
    return [
        evaluate_config(item, VegetationIndex(index), ThresholdMethod(method), min_distance)
        for index in indices
        for method in methods
        for min_distance in min_distances
    ]


def run_grid(
    images: pd.DataFrame,
    indices: Sequence[VegetationIndex] = RGB_INDICES,
    methods: Sequence[ThresholdMethod] = SEARCH_METHODS,
    min_distances: Sequence[int] = SEARCH_MIN_DISTANCES,
    workers: int = 6,
) -> pd.DataFrame:
    """One row per image x configuration; the images run in parallel."""
    job = ([i.value for i in indices], [m.value for m in methods], list(min_distances))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_image_worker, plot, site, *job)
            for plot, site in zip(images["plot"], images["site"])
        ]
        for future in as_completed(futures):
            rows += future.result()
    return pd.DataFrame(rows).sort_values(["image_id", *CONFIG_COLUMNS]).reset_index(drop=True)


def summarize_grid(
    rows: pd.DataFrame,
    config_columns: Sequence[str] = CONFIG_COLUMNS,
    segments_column: str = "n_segments",
) -> pd.DataFrame:
    """
    One row per configuration, best first. Recall and best IoU are pooled over the crowns.
    Order: recall at IoU > 0.4, recall at IoU > 0.5, mean best IoU, then the fewest segments.
    `segments_column` holds the segments produced (SLIC uses `n_segments` for its parameter).
    """
    config_columns = list(config_columns)
    grouped = rows.groupby(config_columns)
    summary = grouped.agg(
        n_images=("image_id", "nunique"),
        n_references=("n_references", "sum"),
        tp_04=("tp_04", "sum"),
        tp_05=("tp_05", "sum"),
        sum_best_iou=("sum_best_iou", "sum"),
        segments_per_image=(segments_column, "mean"),
        over_segmented_fraction=("over_segmented_fraction", "mean"),
        mask_fraction=("mask_fraction", "mean"),
        crown_pixels_in_mask=("crown_pixels_in_mask", "mean"),
        n_images_failed=("status", lambda s: int((s != "ok").sum())),
    ).reset_index()
    fallback = rows["method_used"].notna() & (rows["method_used"] != rows["method"])
    n_fallback = fallback.groupby([rows[c] for c in config_columns]).sum().rename("n_images_fallback")
    summary = summary.merge(n_fallback.reset_index(), on=config_columns)

    summary["recall_04"] = summary["tp_04"] / summary["n_references"]
    summary["recall_05"] = summary["tp_05"] / summary["n_references"]
    summary["mean_best_iou"] = summary["sum_best_iou"] / summary["n_references"]
    summary = summary.drop(columns="sum_best_iou").sort_values(
        [*RANKING_COLUMNS, "segments_per_image"], ascending=[False, False, False, True]
    )
    return summary.reset_index(drop=True)
