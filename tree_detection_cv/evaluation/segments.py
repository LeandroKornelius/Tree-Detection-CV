"""
Per-segment description and reference-free indicators of a segmentation.

None of these quantities says whether a segment IS a crown; they help to spot failure modes
(chain merging, slivers) when no reference annotation is available.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.color import rgb2lab
from skimage.measure import regionprops
from skimage.morphology import convex_hull_image, disk

from ..config import AREA_PROTOCOLS


def filter_by_area(labels: np.ndarray, min_area: int, max_area: int) -> np.ndarray:
    """Labels with every segment outside [min_area, max_area] set to 0 (labels kept as-is)."""
    areas = np.bincount(labels.ravel())
    keep = (areas >= min_area) & (areas <= max_area)
    keep[0] = False
    return np.where(keep[labels], labels, 0)


def shape_solidity(mask: np.ndarray, closing_radius: int = 5) -> float:
    """
    Solidity of the crown SHAPE: gaps are closed (`closing_radius`, px) and holes filled before
    the convex hull. The plain solidity of an NDVI-masked crown is very low (the mask is lacy), so
    it does not separate whole crowns from merged ones; this version does (synthetic check:
    whole round crown ~0.94, two touching crowns ~0.79). Thin straight strips also score high;
    read it together with the eccentricity.
    """
    padded = np.pad(mask, closing_radius + 1)
    filled = ndi.binary_fill_holes(ndi.binary_closing(padded, structure=disk(closing_radius)))
    return float(filled.sum() / max(convex_hull_image(filled).sum(), 1))


def segment_table(
    labels: np.ndarray,
    rgb: np.ndarray | None = None,
    protocols: dict[str, tuple[int, int]] = AREA_PROTOCOLS,
) -> pd.DataFrame:
    """One row per segment: area, shape, mean CIELAB colour, and pass/fail of each protocol."""
    lab = (
        rgb2lab(rgb.astype(np.float64) / (255.0 if rgb.max() > 1 else 1.0))
        if rgb is not None
        else None
    )
    rows = []
    for p in regionprops(labels):
        row = {
            "label": p.label,
            "area": int(p.area),
            "solidity": round(shape_solidity(p.image), 3),
            "solidity_raw": round(float(p.solidity), 3),
            "eccentricity": round(float(p.eccentricity), 3),
        }
        if lab is not None:
            px = lab[p.coords[:, 0], p.coords[:, 1]]
            row |= {
                "L": round(float(px[:, 0].mean()), 2),
                "a": round(float(px[:, 1].mean()), 2),
                "b": round(float(px[:, 2].mean()), 2),
                "std_lab": round(float(px.std(axis=0).mean()), 2),
            }
        for name, (lo, hi) in protocols.items():
            row[name] = lo <= p.area <= hi
        rows.append(row)
    return pd.DataFrame(rows)


def summary_indicators(table: pd.DataFrame, max_area: int | None = None) -> dict:
    """
    Reference-free indicators of one segmentation:
        n_segments, median/max area, n_at_area_cap (segments within 5% of max_area: chain merging
        stopped by the cap), area-weighted shape solidity, share of the area in irregular segments
        (shape solidity < 0.8), and candidates per protocol.
    """
    if table.empty:
        return {"n_segments": 0}
    area = table["area"]
    out = {
        "n_segments": len(table),
        "area_median": int(area.median()),
        "area_max": int(area.max()),
        "n_at_area_cap": int((area >= 0.95 * max_area).sum()) if max_area else 0,
        "solidity_weighted": round(float((table["solidity"] * area).sum() / area.sum()), 3),
        "pct_area_irregular": round(
            100 * float(area[table["solidity"] < 0.8].sum() / area.sum()), 1
        ),
    }
    for name in AREA_PROTOCOLS:
        if name in table:
            out[f"candidates_{name}"] = int(table[name].sum())
    return out
