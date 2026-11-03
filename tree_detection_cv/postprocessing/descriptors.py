"""
Per-segment shape descriptors for the crown filter.

For every segment of a label image:

    centre = argmax of the segment's own EDT (ties -> closest to the centroid)
    N rays from the centre, marched in steps of Δ until the first background pixel
    -> mean radius r̄, std σ, CV = σ / r̄
    -> star adherence = |star polygon ∩ segment| / |segment|

This is the expensive part of the filter and runs once per image. Everything
after it (thresholds, classification, sweeps) only reads the returned table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.draw import polygon as draw_polygon
from skimage.measure import regionprops

from ..config import (
    CROWN_FILTER_CENTER_TIE_TOL,
    CROWN_FILTER_N_RAYS,
    CROWN_FILTER_RAY_STEP,
)

DESCRIPTOR_COLUMNS: tuple[str, ...] = (
    "area",
    "log_area",
    "center_row",
    "center_col",
    "r_inscribed",
    "r_mean",
    "r_std",
    "cv",
    "adherence",
    "touches_border",
)


def touches_border(bbox: tuple[int, int, int, int], shape: tuple[int, int]) -> bool:
    """
    True when a `regionprops` bbox (min_row, min_col, max_row, max_col; max exclusive)
    reaches the image edge. Shared by every filter so they all use one definition.
    """
    min_r, min_c, max_r, max_c = bbox
    return bool(min_r == 0 or min_c == 0 or max_r == shape[0] or max_c == shape[1])


def segment_crop(region_image: np.ndarray) -> np.ndarray:
    """
    Pads the bbox crop of one segment with a 1-px False frame and fills holes.

    The frame guarantees that the EDT treats the crop edge as background and that
    every ray meets a background pixel before leaving the array. A crop pixel
    (r, c) maps to image coordinates (r + min_row - 1, c + min_col - 1).
    """
    seg = np.pad(np.asarray(region_image, dtype=bool), 1)
    return ndi.binary_fill_holes(seg)


def segment_center(
    seg: np.ndarray, tie_tol: float = CROWN_FILTER_CENTER_TIE_TOL
) -> tuple[float, float, float]:
    """
    Returns (row, col, r_inscribed) in crop coordinates.

    The centre is the pixel farthest from the segment boundary (EDT maximum), so it
    always lies inside the segment. Pixels within `tie_tol` of the maximum form the
    plateau; among them, the one closest to the centroid is chosen, which makes the
    result deterministic instead of depending on raster order.
    """
    edt = ndi.distance_transform_edt(seg)
    r_max = float(edt.max())
    candidates = np.argwhere(edt >= r_max - tie_tol)
    centroid = np.argwhere(seg).mean(axis=0)
    best = candidates[np.argmin(((candidates - centroid) ** 2).sum(axis=1))]
    return float(best[0]), float(best[1]), r_max


def ray_directions(n_rays: int = CROWN_FILTER_N_RAYS) -> tuple[np.ndarray, np.ndarray]:
    """
    Unit vectors (d_row, d_col) for θ_j = 2πj/N, j = 0..N-1.
    θ = 0 points right; angles grow counter-clockwise on screen (row axis points down).
    """
    theta = 2.0 * np.pi * np.arange(n_rays) / n_rays
    return -np.sin(theta), np.cos(theta)


def cast_rays(
    seg: np.ndarray,
    center: tuple[float, float],
    n_rays: int = CROWN_FILTER_N_RAYS,
    step: float = CROWN_FILTER_RAY_STEP,
) -> np.ndarray:
    """
    Distance (px) from `center` to the segment boundary along each ray, shape (n_rays,).

    All rays are marched at once: samples at t = 0, Δ, 2Δ, ... are rounded to the
    nearest pixel and the first sample outside the segment, index m, is found.
    The boundary is placed half-way between the last inside and first outside
    sample: d = (m - 0.5)·Δ, so the discretisation bias is at most Δ/2.
    `seg` must be padded (see `segment_crop`).
    """
    d_row, d_col = ray_directions(n_rays)
    t = np.arange(0.0, np.hypot(*seg.shape) + step, step)
    rows = np.rint(center[0] + np.outer(d_row, t)).astype(np.intp)
    cols = np.rint(center[1] + np.outer(d_col, t)).astype(np.intp)
    np.clip(rows, 0, seg.shape[0] - 1, out=rows)
    np.clip(cols, 0, seg.shape[1] - 1, out=cols)
    first_out = np.argmax(~seg[rows, cols], axis=1)
    return np.maximum(first_out - 0.5, 0.0) * step


def star_polygon_mask(
    shape: tuple[int, int], center: tuple[float, float], distances: np.ndarray
) -> np.ndarray:
    """Rasterises the star polygon whose j-th vertex is centre + d_j · u_j."""
    d_row, d_col = ray_directions(len(distances))
    rr, cc = draw_polygon(
        center[0] + distances * d_row, center[1] + distances * d_col, shape=shape
    )
    mask = np.zeros(shape, dtype=bool)
    mask[rr, cc] = True
    return mask


def star_adherence(
    seg: np.ndarray, center: tuple[float, float], distances: np.ndarray
) -> float:
    """
    |star polygon ∩ segment| / |segment|, in [0, 1].

    ~1 for any shape that is star-convex from its centre (discs, ellipses).
    It only drops for fusions with a narrow waist (e.g. two r=16 disks 30 px apart:
    ~0.77); heavily overlapping fusions stay star-convex from the EDT maximum and
    score like a single elongated crown (~0.96). The intersection is needed because polygon edges of a
    non-convex segment can leave the segment even with all vertices inside.
    """
    poly = star_polygon_mask(seg.shape, center, distances)
    return float((seg & poly).sum() / seg.sum())


def compute_descriptors(
    labels: np.ndarray,
    n_rays: int = CROWN_FILTER_N_RAYS,
    step: float = CROWN_FILTER_RAY_STEP,
    tie_tol: float = CROWN_FILTER_CENTER_TIE_TOL,
    return_rays: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[int, np.ndarray]]:
    """
    One row per label (0 is background), indexed by `label`, with DESCRIPTOR_COLUMNS.

    `area` is the raw pixel count A_i (holes not filled), as in the plan; the shape
    descriptors use the hole-filled segment, so internal mask gaps do not stop rays.
    With `return_rays=True` also returns {label: distances}, used only for plots.
    """
    labels = np.asarray(labels)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("`labels` must be a 2-D integer array.")
    if labels.size and labels.min() < 0:
        raise ValueError("`labels` must be non-negative (0 = background).")
    if n_rays < 3 or step <= 0:
        raise ValueError("Need n_rays >= 3 and step > 0.")

    height, width = labels.shape
    rows: list[dict] = []
    rays: dict[int, np.ndarray] = {}

    for region in regionprops(labels):
        min_r, min_c, max_r, max_c = region.bbox
        seg = segment_crop(region.image)
        c_row, c_col, r_in = segment_center(seg, tie_tol)
        dist = cast_rays(seg, (c_row, c_col), n_rays, step)

        r_mean = float(dist.mean())
        r_std = float(dist.std())  # population std, as in the plan (1/N)
        area = int(region.area)
        rows.append(
            {
                "label": int(region.label),
                "area": area,
                "log_area": float(np.log(area)),
                "center_row": c_row + min_r - 1,
                "center_col": c_col + min_c - 1,
                "r_inscribed": r_in,
                "r_mean": r_mean,
                "r_std": r_std,
                "cv": r_std / r_mean if r_mean > 0 else np.nan,
                "adherence": star_adherence(seg, (c_row, c_col), dist),
                "touches_border": touches_border(region.bbox, (height, width)),
            }
        )
        if return_rays:
            rays[int(region.label)] = dist

    if rows:
        table = pd.DataFrame(rows).set_index("label")
    else:
        table = pd.DataFrame(
            columns=DESCRIPTOR_COLUMNS, index=pd.Index([], dtype=np.int64, name="label")
        )
    table["touches_border"] = table["touches_border"].astype(bool)
    table = table[list(DESCRIPTOR_COLUMNS)]
    return (table, rays) if return_rays else table
