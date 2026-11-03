"""
Figures for the crown filter.

Class colours are a fixed categorical order (validated for colour-vision
deficiency); every figure carries a labelled legend, so identity never depends
on colour alone.
"""

from __future__ import annotations

from collections.abc import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from skimage.segmentation import find_boundaries

from ..postprocessing.descriptors import ray_directions
from ..types.crown_filter_result import CrownFilterResult
from ..types.robust_threshold import RobustThreshold
from ..types.segment_class import SegmentClass

CLASS_COLORS = {
    SegmentClass.NORMAL.value: "#2a78d6",
    SegmentClass.SMALL.value: "#eb6834",
    SegmentClass.LARGE_CANDIDATE.value: "#1baf7a",
    SegmentClass.BORDER.value: "#eda100",
}
CRITERION_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # same fixed order
CLASS_LABELS_PT = {
    SegmentClass.NORMAL.value: "normal",
    SegmentClass.SMALL.value: "pequena",
    SegmentClass.LARGE_CANDIDATE.value: "candidata a fusão",
    SegmentClass.BORDER.value: "borda",
}
INK, MUTED = "#1f1f1e", "#6b6a64"


def _as_float_rgb(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb)
    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, axis=-1)
    rgb = rgb[..., :3].astype(float)
    return rgb / 255.0 if rgb.max() > 1.0 else rgb


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK)
    ax.grid(color="#e4e3dd", linewidth=0.6)
    ax.set_axisbelow(True)


def plot_segment_classes(
    rgb: np.ndarray,
    labels: np.ndarray,
    table: pd.DataFrame,
    ax: plt.Axes | None = None,
    thickness: int = 1,
) -> plt.Axes:
    """Segment contours over the RGB image, coloured by `segment_class`."""
    ax = ax or plt.subplots(figsize=(7, 7))[1]
    img = _as_float_rgb(rgb).copy()
    labels = np.asarray(labels)

    lut = np.full(int(labels.max(initial=0)) + 1, -1, dtype=int)
    order = list(CLASS_COLORS)
    lut[table.index.to_numpy()] = [order.index(c) for c in table["segment_class"]]
    class_img = lut[labels]

    bounds = find_boundaries(labels, mode="inner")
    if thickness > 1:
        from scipy import ndimage as ndi

        grown = ndi.grey_dilation(np.where(bounds, class_img, -1), size=thickness)
        bounds = grown >= 0
        class_img = np.where(bounds, grown, class_img)
    for i, name in enumerate(order):
        sel = bounds & (class_img == i)
        img[sel] = np.array([int(CLASS_COLORS[name][k : k + 2], 16) for k in (1, 3, 5)]) / 255

    ax.imshow(img)
    ax.set_axis_off()
    counts = table["segment_class"].value_counts()
    handles = [Patch(facecolor=CLASS_COLORS[c], edgecolor="none",
                     label=f"{CLASS_LABELS_PT[c]} ({counts.get(c, 0)})") for c in order]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False,
              labelcolor=INK)
    return ax


def plot_star_polygons(
    rgb: np.ndarray,
    table: pd.DataFrame,
    rays: dict[int, np.ndarray],
    label_ids: Iterable[int],
    ax: plt.Axes | None = None,
    pad: int = 10,
) -> plt.Axes:
    """
    Centre, rays and star polygon of the chosen segments (method figure / debugging).
    `rays` comes from `compute_descriptors(..., return_rays=True)`. The view is
    cropped to the union of the chosen segments plus `pad` px.
    """
    ax = ax or plt.subplots(figsize=(6, 6))[1]
    label_ids = list(label_ids)
    ax.imshow(_as_float_rgb(rgb))
    all_r, all_c = [], []
    for lab in label_ids:
        d = rays[lab]
        cr, cc = table.loc[lab, ["center_row", "center_col"]]
        d_row, d_col = ray_directions(len(d))
        vr, vc = cr + d * d_row, cc + d * d_col
        for r, c in zip(vr, vc):
            ax.plot([cc, c], [cr, r], color="#ffffff", linewidth=0.6, alpha=0.7)
        ax.plot(np.r_[vc, vc[0]], np.r_[vr, vr[0]], color="#e34948", linewidth=2)
        ax.plot(cc, cr, "o", markersize=8, color="#ffffff", markeredgecolor=INK)
        ax.annotate(f"CV={table.loc[lab, 'cv']:.2f}\nader.={table.loc[lab, 'adherence']:.2f}",
                    (cc, cr), xytext=(6, 6), textcoords="offset points", fontsize=8,
                    color=INK, bbox=dict(boxstyle="round,pad=0.2", fc="#ffffff", ec="none", alpha=0.8))
        all_r += [vr.min(), vr.max()]
        all_c += [vc.min(), vc.max()]
    if all_r:
        ax.set_xlim(min(all_c) - pad, max(all_c) + pad)
        ax.set_ylim(max(all_r) + pad, min(all_r) - pad)
    ax.set_axis_off()
    ax.legend(handles=[Line2D([], [], color="#e34948", linewidth=2, label="polígono estrelado"),
                       Line2D([], [], marker="o", color="none", markerfacecolor="#ffffff",
                              markeredgecolor=INK, markersize=8, label="centro (máx. da EDT)")],
              loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, labelcolor=INK)
    return ax


def _threshold_lines(ax, t: RobustThreshold, transform=lambda v: v):
    if np.isfinite(t.center):
        center = t.center if t.log_space else t.center
        ax.axvline(center, color=MUTED, linewidth=1.2, linestyle="-")
    if t.valid:
        ax.axvline(transform(t.value), color=INK, linewidth=1.2, linestyle="--")


def plot_descriptor_histograms(result: CrownFilterResult, bins: int = 30) -> plt.Figure:
    """
    Histograms of ln(area), CV and adherence over non-border segments, with the
    median (solid) and each valid threshold (dashed). Invalid thresholds are omitted
    and reported in the panel title.
    """
    t = result.table[result.table["segment_class"] != SegmentClass.BORDER.value]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    panels = [
        ("ln(área) [px]", t["log_area"], [result.t_small, result.t_large_size], np.log),
        ("CV dos raios", t["cv"], [result.t_large_cv], lambda v: v),
        ("aderência estrelar", t["adherence"], [result.t_large_adherence], lambda v: v),
    ]
    for ax, (title, values, thresholds, transform) in zip(axes, panels):
        _style(ax)
        ax.hist(values.dropna(), bins=bins, color=CLASS_COLORS[SegmentClass.NORMAL.value],
                edgecolor="#ffffff", linewidth=0.8)
        for th in thresholds:
            _threshold_lines(ax, th, transform)
        invalid = [th for th in thresholds if not th.valid]
        ax.set_title(title + (" (limiar inválido)" if invalid else ""), color=INK, fontsize=10)
        ax.set_ylabel("segmentos", color=INK)
    axes[0].legend(handles=[Line2D([], [], color=MUTED, linewidth=1.2, label="mediana"),
                            Line2D([], [], color=INK, linewidth=1.2, linestyle="--",
                                   label=f"limiar (k={result.k_large:g}/{result.k_small:g})")],
                   frameon=False, fontsize=8, labelcolor=INK)
    return fig


def plot_flag_pr_curve(sweep: pd.DataFrame, ax: plt.Axes | None = None) -> plt.Axes:
    """
    Precision x recall of the large flag, one line per criterion, points = k values
    (pass the output of `aggregate_confusion`, or of `sweep_k` for one image).
    Only the extreme k of each line is labelled.
    """
    ax = ax or plt.subplots(figsize=(6, 5))[1]
    _style(ax)
    markers = ["o", "s", "^", "D"]
    for i, (crit, df) in enumerate(sweep.groupby("criterion", sort=False)):
        df = df.sort_values("k")
        ax.plot(df["recall"], df["precision"], color=CRITERION_COLORS[i % 4], linewidth=2,
                marker=markers[i % 4], markersize=8, label=str(crit))
        for _, row in df.iloc[[0, -1]].iterrows():
            if np.isfinite(row["recall"]) and np.isfinite(row["precision"]):
                ax.annotate(f"k={row['k']:g}", (row["recall"], row["precision"]),
                            xytext=(5, 4), textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("recall da sinalização", color=INK)
    ax.set_ylabel("precisão da sinalização", color=INK)
    ax.legend(title="critério", frameon=False, labelcolor=INK)
    return ax
