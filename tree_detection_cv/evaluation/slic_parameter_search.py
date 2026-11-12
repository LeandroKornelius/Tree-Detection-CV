"""
Grid search of the SLIC parameters (n_segments x compactness x sigma x threshold method x
vegetation index) on NEON images, scored against the field-delineated polygons.

Same images, scores and ranking as the Watershed search (`watershed_parameter_search`): the
annotation is partial, so configurations are ranked by recall and best IoU, never by precision.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from time import perf_counter

import numpy as np
import pandas as pd

from ..features.vegetation_index import RGB_INDEX_FUNCTIONS
from ..segmentation.slic import segment_slic
from ..types.eval_image import EvalImage
from ..types.scale_mode import ScaleMode
from ..types.slic_result import SlicResult
from ..types.threshold_methods import ThresholdMethod
from ..types.vegetation_index import VegetationIndex
from .external_data import load_neon
from .scaling import scale_params, threshold_overrides
from .watershed_parameter_search import (
    EMPTY_MASK_MESSAGE,
    RGB_INDICES,
    SEARCH_METHODS,
    crown_mask_share,
    score_labels,
    summarize_grid,
)

SLIC_SEARCH_N_SEGMENTS = (25, 50, 100, 200, 400, 800, 1200)
SLIC_SEARCH_COMPACTNESS = (1.0, 3.0, 10.0, 30.0, 100.0)
SLIC_SEARCH_SIGMA = (0.0, 0.5, 1.0, 2.0)
SLIC_SEARCH_IMAGES_PER_SITE = 5

SLIC_CONFIG_COLUMNS = ["index", "method", "n_segments", "compactness", "sigma"]


def run_slic(
    rgb: np.ndarray,
    index: VegetationIndex,
    method: ThresholdMethod,
    n_segments: int,
    compactness: float,
    sigma: float,
) -> SlicResult:
    """The package's SLIC; threshold windows converted to the 10 cm of the external image."""
    return segment_slic(
        rgb,
        RGB_INDEX_FUNCTIONS[index](rgb),
        threshold_method=method,
        n_segments=n_segments,
        compactness=compactness,
        sigma=sigma,
        index=index,
        threshold_params=threshold_overrides(scale_params(ScaleMode.RESCALED, rgb.shape[:2])),
    )


def evaluate_slic_config(
    item: EvalImage,
    index: VegetationIndex,
    method: ThresholdMethod,
    n_segments: int,
    compactness: float,
    sigma: float,
) -> dict:
    """One row: a configuration on one image; a failure counts as finding no crown."""
    row = {
        "image_id": item.image_id,
        "group": item.group,
        "index": index.value,
        "method": method.value,
        "n_segments": n_segments,
        "compactness": compactness,
        "sigma": sigma,
    }
    start = perf_counter()
    try:
        result = run_slic(item.rgb, index, method, n_segments, compactness, sigma)
        labels, status = result.labels, "ok"
        row |= {
            "method_used": result.threshold_method.value,
            "mask_fraction": float(result.mask.mean()),
            "crown_pixels_in_mask": crown_mask_share(result.mask, item.gt),
        }
    except ValueError as exc:
        status = "mascara_vazia" if EMPTY_MASK_MESSAGE in str(exc) else f"erro: {exc}"[:200]
        labels = np.zeros(item.rgb.shape[:2], dtype=np.int32)
        row |= {"method_used": None, "mask_fraction": 0.0, "crown_pixels_in_mask": 0.0}
    # `n_segments` is the SLIC request; the score keeps the segments actually produced
    scores = score_labels(labels, item.gt)
    scores["n_segments_found"] = scores.pop("n_segments")
    return row | scores | {"status": status, "seconds": perf_counter() - start}


def _image_worker(plot: str, site: str, grid: list[tuple]) -> list[dict]:
    item = load_neon(plot, site)
    return [
        evaluate_slic_config(item, VegetationIndex(index), ThresholdMethod(method), *slic_params)
        for index, method, *slic_params in grid
    ]


def run_slic_grid(
    images: pd.DataFrame,
    indices: Sequence[VegetationIndex] = RGB_INDICES,
    methods: Sequence[ThresholdMethod] = SEARCH_METHODS,
    n_segments: Sequence[int] = SLIC_SEARCH_N_SEGMENTS,
    compactness: Sequence[float] = SLIC_SEARCH_COMPACTNESS,
    sigma: Sequence[float] = SLIC_SEARCH_SIGMA,
    workers: int = 6,
) -> pd.DataFrame:
    """One row per image x configuration; the images run in parallel."""
    grid = list(product(
        [i.value for i in indices], [m.value for m in methods], n_segments, compactness, sigma
    ))
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(_image_worker, plot, site, grid)
            for plot, site in zip(images["plot"], images["site"])
        ]
        for future in as_completed(futures):
            rows += future.result()
    return pd.DataFrame(rows).sort_values(["image_id", *SLIC_CONFIG_COLUMNS]).reset_index(drop=True)


def summarize_slic_grid(rows: pd.DataFrame) -> pd.DataFrame:
    """Same ranking as the Watershed search, over the SLIC configuration columns."""
    return summarize_grid(rows, SLIC_CONFIG_COLUMNS, segments_column="n_segments_found")
