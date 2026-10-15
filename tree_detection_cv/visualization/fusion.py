"""
Figures for inspecting superpixel fusion. Every function returns a matplotlib Figure and never
calls show() or savefig(), so the caller decides (notebook display, file, both).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from matplotlib.figure import Figure
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.color import label2rgb
from skimage.segmentation import mark_boundaries

from ..evaluation.segments import filter_by_area
from ..types.fusion import FusionResult

SLIC_COLOR = (1.0, 0.3, 0.0)
FUSION_COLOR = (0.0, 0.7, 1.0)
CANDIDATE_COLOR = (0.2, 1.0, 0.4)


def _off(ax):
    ax.set_axis_off()
    return ax


def _rgb(image: np.ndarray) -> np.ndarray:
    """Float images can exceed 1 by rounding (e.g. 1.0000001); clip to keep imshow quiet."""
    return np.clip(image, 0.0, 1.0)


def _labels_of(item) -> np.ndarray:
    return item.labels if isinstance(item, FusionResult) else item


def fusion_panel(
    masked_rgb: np.ndarray,
    slic_labels: np.ndarray,
    result: FusionResult,
    table: pd.DataFrame,
    protocol: tuple[str, tuple[int, int]],
    title: str = "",
) -> Figure:
    """
    Six panels: masked RGB | SLIC boundaries | fusion boundaries | coloured segments |
    candidates of `protocol` | six largest segments with area and shape solidity.
    """
    name, (lo, hi) = protocol
    labels = result.labels
    fig, axes = plt.subplots(2, 3, figsize=(20, 13), layout="constrained")
    _off(axes[0, 0]).imshow(_rgb(masked_rgb))
    axes[0, 0].set_title("Masked RGB")
    _off(axes[0, 1]).imshow(_rgb(mark_boundaries(masked_rgb, slic_labels, color=SLIC_COLOR)))
    axes[0, 1].set_title(f"SLIC — {result.n_input} segments")
    _off(axes[0, 2]).imshow(_rgb(mark_boundaries(masked_rgb, labels, color=FUSION_COLOR)))
    axes[0, 2].set_title(
        f"{result.method.value} — {result.n_output} segments | {result.n_merges} merges | "
        f"{result.elapsed_s:.2f}s"
    )
    _off(axes[1, 0]).imshow(_rgb(label2rgb(labels, image=masked_rgb, bg_label=0, alpha=0.45)))
    axes[1, 0].set_title("Segments")

    candidates = filter_by_area(labels, lo, hi)
    shown = masked_rgb.copy()
    shown[candidates == 0] = 0.08
    _off(axes[1, 1]).imshow(_rgb(mark_boundaries(shown, candidates, color=CANDIDATE_COLOR)))
    axes[1, 1].set_title(
        f"{name} [{lo:,}–{hi:,} px] — {len(np.unique(candidates)) - 1} candidates"
    )

    top = table.nlargest(6, "area") if not table.empty else table
    colors = plt.cm.tab10(np.arange(len(top)))[:, :3]
    shown = masked_rgb * 0.25
    for color, (_, row) in zip(colors, top.iterrows()):
        sel = labels == row["label"]
        shown[sel] = 0.5 * masked_rgb[sel] + 0.5 * color
    _off(axes[1, 2]).imshow(_rgb(shown))
    axes[1, 2].set_title("Six largest segments")
    axes[1, 2].legend(
        handles=[
            Patch(color=c, label=f"{int(r['area']):,} px | solidity {r['solidity']:.2f}")
            for c, (_, r) in zip(colors, top.iterrows())
        ],
        loc="lower right",
        fontsize=8,
        framealpha=0.8,
    )
    fig.suptitle(f"{title}\n{result.method.value} {result.params}", fontsize=11)
    return fig


def method_comparison(
    masked_rgb: np.ndarray, results: Mapping[str, FusionResult | np.ndarray], title: str = ""
) -> Figure:
    """One column per method: segments coloured over the image, with count and largest area."""
    fig, axes = plt.subplots(
        1, len(results), figsize=(6 * len(results), 6.4), squeeze=False, layout="constrained"
    )
    for ax, (name, item) in zip(axes[0], results.items()):
        labels = _labels_of(item)
        areas = np.bincount(labels.ravel())[1:]
        areas = areas[areas > 0]
        _off(ax).imshow(_rgb(label2rgb(labels, image=masked_rgb, bg_label=0, alpha=0.45)))
        ax.set_title(
            f"{name}\n{len(areas)} segments | largest {int(areas.max()):,} px", fontsize=10
        )
    fig.suptitle(title, fontsize=12)
    return fig


def parameter_grid(
    masked_rgb: np.ndarray,
    grid: Mapping[tuple, np.ndarray],
    row_values: Sequence,
    col_values: Sequence,
    row_name: str,
    col_name: str,
    title: str = "",
) -> Figure:
    """`grid[(row_value, col_value)]` = labels; one panel per combination."""
    fig, axes = plt.subplots(
        len(row_values),
        len(col_values),
        figsize=(6 * len(col_values), 6 * len(row_values)),
        squeeze=False,
        layout="constrained",
    )
    for i, rv in enumerate(row_values):
        for j, cv in enumerate(col_values):
            labels = grid[(rv, cv)]
            areas = np.bincount(labels.ravel())[1:]
            areas = areas[areas > 0]
            ax = _off(axes[i, j])
            ax.imshow(_rgb(label2rgb(labels, image=masked_rgb, bg_label=0, alpha=0.45)))
            ax.set_title(
                f"{row_name}={rv} | {col_name}={cv}\n{len(areas)} segments | "
                f"largest {int(areas.max()):,} px",
                fontsize=10,
            )
    fig.suptitle(title, fontsize=12)
    return fig


def pair_diagnostics(
    pairs: pd.DataFrame,
    color_threshold: float | None = None,
    max_std_increase: float | None = None,
    title: str = "",
) -> Figure:
    """Histograms of the per-pair quantities from `fusion.diagnostics.pair_table`."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.5), layout="constrained")
    std_parts = pd.concat([pairs["std_a"], pairs["std_b"]])
    axes[0].hist(std_parts, bins=40, color="steelblue")
    axes[0].set_title("Std (CIELAB) of single superpixels")
    axes[1].hist(pairs["std_increase"], bins=40, color="seagreen")
    axes[1].axvline(0, color="k", lw=0.8)
    if max_std_increase is not None:
        axes[1].axvline(max_std_increase, color="red", ls="--", label="max_std_increase")
        axes[1].legend()
    axes[1].set_title("Std increase when merging a pair")
    axes[2].hist(pairs["color_distance"], bins=40, color="darkorange")
    if color_threshold is not None:
        axes[2].axvline(color_threshold, color="red", ls="--", label="color_threshold")
        axes[2].legend()
    axes[2].set_title("Colour distance between neighbours")
    fig.suptitle(title, fontsize=12)
    return fig
