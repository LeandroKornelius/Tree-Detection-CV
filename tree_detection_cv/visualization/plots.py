"""
Rendering for the segmentation pipeline's outputs.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.color import label2rgb

from ..types.area_filter_result import AreaFilterResult
from ..types.slic_result import SlicResult
from ..types.watershed_result import WatershedResult
from .crown_filter_plots import plot_segment_classes

CONTOUR_COLOR_BGR = (0, 255, 0)


def _format_threshold(threshold: float | np.ndarray) -> str:
    """Scalar thresholds print as-is; local/multi-level ones are summarized."""
    if np.ndim(threshold) == 0:
        return f"{float(threshold):.3f}"
    if np.ndim(threshold) == 1:
        return "[" + ", ".join(f"{t:.3f}" for t in threshold) + "]"
    return f"local (mean {np.nanmean(threshold):.3f})"


def _save_panel(image: np.ndarray, title: str, out_path: Path, cmap: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(image, cmap=cmap)
    ax.set_title(title, fontsize=9, wrap=True)
    ax.axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_watershed_diagnostics(rgb: np.ndarray, result: WatershedResult, out_dir: Path) -> None:
    """Saves one annotated PNG per intermediate stage of a segment_watershed run."""
    _save_panel(
        result.mask,
        f"{result.vegetation_index.value} mask — method: {result.threshold_method.value}, threshold: {_format_threshold(result.threshold)}",
        out_dir / "01_vegetation_mask.png",
        cmap="Greens",
    )
    if result.gray_mask is not None:
        _save_panel(
            result.segmentation_mask,
            f"Grayscale AND {result.vegetation_index.value} mask — method: "
            f"{result.gray_threshold_method.value}, threshold: {_format_threshold(result.gray_threshold)}",
            out_dir / "01b_gray_and_vegetation_mask.png",
            cmap="Greens",
        )
    _save_panel(
        np.where(result.segmentation_mask, -result.surface, np.nan),
        "Watershed surface — grayscale within the segmentation mask (dark = crown boundaries)",
        out_dir / "02_watershed_surface.png",
        cmap="gray",
    )
    _save_panel(
        result.distance,
        "Distance transform of the segmentation mask (marker source)",
        out_dir / "03_distance_transform.png",
        cmap="hot",
    )
    _save_panel(
        label2rgb(result.labels, image=rgb, bg_label=0),
        f"Watershed raw segments — n_segments: {result.n_segments}, markers: {result.n_markers}",
        out_dir / "04_segmentation.png",
    )


def save_slic_diagnostics(rgb: np.ndarray, result: SlicResult, out_dir: Path) -> None:
    """Saves one annotated PNG per intermediate stage of a segment_slic run."""
    _save_panel(
        result.mask,
        f"{result.vegetation_index.value} mask — method: {result.threshold_method.value}, threshold: {_format_threshold(result.threshold)}",
        out_dir / "01_vegetation_mask.png",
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
    Draws a green contour for every segment filtered kept
    """
    overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    for region in filtered.valid_regions:
        segment_mask = (filtered.labels == region.label).astype(np.uint8)
        contours, _ = cv2.findContours(segment_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, CONTOUR_COLOR_BGR, 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)


def save_labels_contour_overlay(rgb: np.ndarray, labels: np.ndarray, out_path: Path) -> None:
    """
    Same overlay as `save_contour_overlay`, for any labels array (0 = background),
    e.g. the crown filter output, which has no `AreaFilterResult`.
    """
    overlay = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
    for label in np.unique(labels):
        if label == 0:
            continue
        segment_mask = (labels == label).astype(np.uint8)
        contours, _ = cv2.findContours(segment_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, CONTOUR_COLOR_BGR, 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), overlay)


def save_crown_filter_classes(
    rgb: np.ndarray, labels: np.ndarray, table: pd.DataFrame, out_path: Path
) -> None:
    """Saves the segment contours coloured by crown-filter class (`plot_segment_classes`)."""
    fig, ax = plt.subplots(figsize=(7, 7))
    plot_segment_classes(rgb, labels, table, ax=ax)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
