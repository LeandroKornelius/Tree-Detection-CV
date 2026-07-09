"""
Rendering for the segmentation pipeline's outputs.

Two kinds of images come out of `segmentation.pipeline`:

- Diagnostic PNGs (data/interim): one per intermediate artifact actually used
  by the algorithm (NDVI mask, binary mask, distance transform, masked RGB,
  raw segmentation), rendered with matplotlib so the threshold method/value
  that produced it can be annotated in the title.
- Contour overlay PNGs (data/processed): the final per-protocol result, green
  crown contours drawn directly on the RGB at native resolution (no
  matplotlib chrome) so they can be reloaded programmatically later.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage.color import label2rgb

from ..types.area_filter_result import AreaFilterResult
from ..types.slic_result import SlicResult
from ..types.watershed_result import WatershedResult

CONTOUR_COLOR_BGR = (0, 255, 0)


def _save_panel(image: np.ndarray, title: str, out_path: Path, cmap: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image, cmap=cmap)
    ax.set_title(title, fontsize=9, wrap=True)
    ax.axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_watershed_diagnostics(rgb: np.ndarray, result: WatershedResult, out_dir: Path) -> None:
    """Saves one annotated PNG per intermediate stage of a `segment_watershed` run."""
    _save_panel(
        result.ndvi_mask,
        f"NDVI mask — method: {result.ndvi_method.value}, threshold: {result.ndvi_threshold:.3f}",
        out_dir / "01_ndvi_mask.png",
        cmap="Greens",
    )
    _save_panel(
        result.binary_mask,
        f"Grayscale binarization — method: {result.gray_method.value}, "
        f"threshold: {result.gray_threshold:.3f}",
        out_dir / "02_binary_mask.png",
        cmap="gray",
    )
    _save_panel(
        result.distance,
        "Distance transform (watershed input)",
        out_dir / "03_distance_transform.png",
        cmap="hot",
    )
    _save_panel(
        label2rgb(result.labels, image=rgb, bg_label=0),
        f"Watershed raw segments — n_segments: {result.n_segments}, markers: {result.n_markers}",
        out_dir / "04_segmentation.png",
    )


def save_slic_diagnostics(rgb: np.ndarray, result: SlicResult, out_dir: Path) -> None:
    """Saves one annotated PNG per intermediate stage of a `segment_slic` run."""
    _save_panel(
        result.ndvi_mask,
        f"NDVI mask — method: {result.ndvi_method.value}, threshold: {result.ndvi_threshold:.3f}",
        out_dir / "01_ndvi_mask.png",
        cmap="Greens",
    )
    _save_panel(
        result.masked_rgb,
        "Vegetation-masked RGB (SLIC input)",
        out_dir / "02_masked_rgb.png",
    )
    _save_panel(
        label2rgb(result.labels, image=rgb, bg_label=0),
        f"SLIC raw segments — n_segments: {result.n_segments}",
        out_dir / "03_segmentation.png",
    )


def save_contour_overlay(rgb: np.ndarray, filtered: AreaFilterResult, out_path: Path) -> None:
    """
    Draws a green contour for every segment `filtered` kept, directly onto
    `rgb`, saved at native resolution via OpenCV (no matplotlib chrome) so
    the overlay can be reloaded as a plain image for downstream use.
    """
    overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    for region in filtered.valid_regions:
        segment_mask = (filtered.labels == region.label).astype(np.uint8)
        contours, _ = cv2.findContours(segment_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, CONTOUR_COLOR_BGR, 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)
