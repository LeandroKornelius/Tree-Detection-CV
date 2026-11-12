"""
Search of the vegetation mask (threshold method x vegetation index) for the Watershed on OAM-TCD.

The mask does not depend on min_distance, so the grid only varies the threshold and the index.
Configurations are ranked by the pixel IoU of the mask against the tree + canopy foreground,
pooled over the images. The recall of the tree instances is a second criterion, measured with
the Watershed that the mask feeds. Precision of the instances is not measurable: the tree
annotation is not exhaustive.

The images of groups.csv are left out of the search, to keep them for the final evaluation.

Usage (downloads the images on the search list):
    python -m tree_detection_cv.evaluation.oam_mask_search
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from time import perf_counter

from loguru import logger
import numpy as np
import pandas as pd
import typer

from .. import config
from ..types.eval_image import EvalImage
from ..types.scale_mode import ScaleMode
from ..types.threshold_methods import ThresholdMethod
from ..types.vegetation_index import VegetationIndex
from .detection_metrics import (
    coverage_fractions,
    drop_ignored_segments,
    pixel_counts,
    pixel_scores,
)
from .external_data import OAM_DIR, OAM_GROUPS, OAM_SEARCH_LIST, load_oam_tcd
from .matching import hungarian_match, overlap_matrix
from .scaling import scale_params
from .watershed_parameter_search import RGB_INDICES, SEARCH_METHODS, run_watershed

MASK_SEARCH_N_IMAGES = 50
MASK_SEARCH_SEED = 0
MASK_SEARCH_MAX_PER_SURVEY = 1  # tiles of one survey come from the same flight
MASK_SEARCH_LIST = OAM_SEARCH_LIST

CONFIG_COLUMNS = ["index", "method"]
EMPTY_MASK_MESSAGE = "mask is empty"


def select_search_images(
    n: int = MASK_SEARCH_N_IMAGES, seed: int = MASK_SEARCH_SEED
) -> pd.DataFrame:
    """Random train tiles, at most one per survey, outside groups.csv and with a known biome."""
    from ..data.download_oam_tcd import load_metadata, select_images

    meta = load_metadata(OAM_DIR)
    reserved = pd.read_csv(OAM_GROUPS)["image_id"]
    meta = meta[~meta["image_id"].isin(reserved) & meta["biome_name"].notna()]
    return select_images(
        meta,
        biome_names=[],
        biomes=sorted(meta["biome"].unique().tolist()),
        split="train",
        n=n,
        max_per_survey=MASK_SEARCH_MAX_PER_SURVEY,
        seed=seed,
        image_ids=[],
    )


def prepare_search_images() -> pd.DataFrame:
    """The search list, downloading whichever of its images are not on disk yet."""
    from ..data.download_oam_tcd import download_selection

    if MASK_SEARCH_LIST.exists():
        selection = pd.read_csv(MASK_SEARCH_LIST)
    else:
        selection = select_search_images()
        selection.to_csv(MASK_SEARCH_LIST, index=False)
    download_selection(selection, OAM_DIR)
    return selection


def foreground_mask(item: EvalImage) -> np.ndarray:
    """Union of the tree and canopy annotations."""
    foreground = item.gt.ignore_mask.copy()
    for crown in item.gt.crowns:
        r0, c0, r1, c1 = crown.bbox
        foreground[r0:r1, c0:c1] |= crown.mask
    return foreground


def evaluate_mask_config(
    item: EvalImage,
    index: VegetationIndex,
    method: ThresholdMethod,
    min_distance: int,
    canopy_ignore_frac: float = config.EVAL_CANOPY_IGNORE_FRAC,
    coverage_frac: float = config.EVAL_COVERAGE_FRAC,
) -> dict:
    """One row: a mask on one image; an empty mask counts as finding nothing."""
    row = {"image_id": item.image_id, "group": item.group, "index": index.value,
           "method": method.value}
    start = perf_counter()
    shape = item.rgb.shape[:2]
    try:
        result = run_watershed(item.rgb, index, method, min_distance)
        labels, mask, status = result.labels, result.mask, "ok"
        row["method_used"] = result.threshold_method.value
    except ValueError as exc:
        status = "mascara_vazia" if EMPTY_MASK_MESSAGE in str(exc) else f"erro: {exc}"[:200]
        labels, mask = np.zeros(shape, dtype=np.int32), np.zeros(shape, dtype=bool)
        row["method_used"] = None

    overlap = overlap_matrix(drop_ignored_segments(labels, item.gt.ignore_mask, canopy_ignore_frac),
                             item.gt)
    iou = overlap.iou
    rows, cols = hungarian_match(iou)
    matched = iou[rows, cols]
    over, _ = coverage_fractions(overlap, coverage_frac)
    return row | pixel_counts(mask, foreground_mask(item)) | {
        "n_trees": len(item.gt),
        "n_canopy_regions": item.n_canopy_regions,
        "n_segments": int(overlap.segment_ids.size),
        "tp_04": int((matched > 0.4).sum()),
        "tp_05": int((matched > 0.5).sum()),
        "over_segmented_fraction": over,
        "mask_fraction": float(mask.mean()),
        "status": status,
        "seconds": perf_counter() - start,
    }


def _image_worker(
    image_id: str, group: str, indices: Sequence[str], methods: Sequence[str], min_distance: int
) -> list[dict]:
    item = load_oam_tcd(image_id, group)
    return [
        evaluate_mask_config(item, VegetationIndex(index), ThresholdMethod(method), min_distance)
        for index in indices
        for method in methods
    ]


def run_mask_grid(
    images: pd.DataFrame,
    indices: Sequence[VegetationIndex] = RGB_INDICES,
    methods: Sequence[ThresholdMethod] = SEARCH_METHODS,
    min_distance: int | None = None,
    workers: int = 6,
) -> pd.DataFrame:
    """One row per image x mask; the images run in parallel."""
    if min_distance is None:
        min_distance = scale_params(ScaleMode.RESCALED, (2048, 2048)).min_distance
    job = ([i.value for i in indices], [m.value for m in methods], min_distance)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_image_worker, str(image_id), str(biome), *job)
            for image_id, biome in zip(images["image_id"], images["biome_name"])
        ]
        for future in as_completed(futures):
            rows += future.result()
    return pd.DataFrame(rows).sort_values(["image_id", *CONFIG_COLUMNS]).reset_index(drop=True)


def summarize_mask_grid(rows: pd.DataFrame) -> pd.DataFrame:
    """
    One row per mask, best first. Pixel metrics and recall are pooled over the images.
    Order: pixel IoU, recall of the trees at IoU > 0.4, recall at IoU > 0.5.
    """
    summary = rows.groupby(CONFIG_COLUMNS).agg(
        n_images=("image_id", "nunique"),
        n_trees=("n_trees", "sum"),
        n_canopy_regions=("n_canopy_regions", "sum"),
        pixel_tp=("pixel_tp", "sum"),
        pixel_fp=("pixel_fp", "sum"),
        pixel_fn=("pixel_fn", "sum"),
        tp_04=("tp_04", "sum"),
        tp_05=("tp_05", "sum"),
        segments_per_image=("n_segments", "mean"),
        over_segmented_fraction=("over_segmented_fraction", "mean"),
        mask_fraction=("mask_fraction", "mean"),
        n_images_failed=("status", lambda s: int((s != "ok").sum())),
    ).reset_index()
    fallback = rows["method_used"].notna() & (rows["method_used"] != rows["method"])
    n_fallback = fallback.groupby([rows[c] for c in CONFIG_COLUMNS]).sum().rename("n_images_fallback")
    summary = summary.merge(n_fallback.reset_index(), on=CONFIG_COLUMNS)

    scores = [
        pixel_scores(tp, fp, fn)
        for tp, fp, fn in zip(summary["pixel_tp"], summary["pixel_fp"], summary["pixel_fn"])
    ]
    summary["pixel_iou"] = [s["iou"] for s in scores]
    summary["pixel_f1"] = [s["f1"] for s in scores]
    summary["pixel_precision"] = summary["pixel_tp"] / (summary["pixel_tp"] + summary["pixel_fp"])
    summary["pixel_recall"] = summary["pixel_tp"] / (summary["pixel_tp"] + summary["pixel_fn"])
    summary["recall_04"] = summary["tp_04"] / summary["n_trees"]
    summary["recall_05"] = summary["tp_05"] / summary["n_trees"]
    return summary.sort_values(
        ["pixel_iou", "recall_04", "recall_05"], ascending=False
    ).reset_index(drop=True)


def main() -> None:
    selection = prepare_search_images()
    logger.success(f"{len(selection)} images ready; list in {MASK_SEARCH_LIST}")


if __name__ == "__main__":
    typer.run(main)
