"""
Figures of the external full-pipeline evaluation (evaluation/evaluate_external.py).

Colours follow the same validated categorical order as `crown_filter_plots` (blue,
orange, aqua: the three slots safe for every pair under colour-vision deficiency);
magnitudes use the single-hue blue ramp. Every figure has a labelled legend or
annotated values, so identity never depends on colour alone.
"""

from __future__ import annotations

from collections.abc import Sequence

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

from ..evaluation.matching import match_one_to_one, overlap_pairs
from ..types.eval_image import EvalImage
from ..types.pipeline_stages import PipelineStages
from .crown_filter_plots import INK, MUTED, _as_float_rgb, _style, plot_segment_classes

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SEQUENTIAL_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"]
)
METRIC_LABELS_PT = {
    "accuracy": "accuracy de delineação",
    "f1": "F1 (média por imagem)",
    "precision": "precisão",
    "recall": "recall",
    "mask_recall": "recall da máscara",
    "mask_iou": "IoU da máscara",
    "missed_rate": "fração de copas perdidas",
}


def _hex_rgb(color: str) -> np.ndarray:
    return np.array([int(color[k : k + 2], 16) for k in (1, 3, 5)]) / 255


def _paint(img: np.ndarray, sel: np.ndarray, color: str) -> None:
    img[sel] = _hex_rgb(color)


def _thick(mask: np.ndarray, width: int) -> np.ndarray:
    if width <= 1:
        return mask
    return ndi.binary_dilation(mask, iterations=width - 1)


def _gt_outline(item: EvalImage) -> np.ndarray:
    outline = np.zeros(item.gt.image_shape, dtype=bool)
    for crown in item.gt.crowns:
        r0, c0, r1, c1 = crown.bbox
        outline[r0:r1, c0:c1] |= find_boundaries(np.pad(crown.mask, 1), mode="inner")[1:-1, 1:-1]
    return outline


def _line_width(shape: tuple[int, int]) -> int:
    return max(1, int(round(max(shape) / 600)))


def plot_pipeline_stages(item: EvalImage, stages: PipelineStages, filter_name: str) -> plt.Figure:
    """
    Six panels of one configuration on one image:
    RGB + reference crowns | index | mask | raw segments | classes | evaluated result.
    """
    from ..evaluation.delineation import delineation_metrics

    rgb = _as_float_rgb(item.rgb)
    width = _line_width(rgb.shape[:2])
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.6), constrained_layout=True)
    axes = axes.ravel()

    # 1. Reference crowns (and ignored regions, dimmed)
    img = rgb.copy()
    if item.gt.ignore_mask is not None:
        img[item.gt.ignore_mask] *= 0.45
    _paint(img, _thick(_gt_outline(item), width), BLUE)
    axes[0].imshow(img)
    axes[0].set_title(f"RGB + referência ({len(item.gt)} copas)", color=INK, fontsize=10)

    # 2. Vegetation index
    raster = stages.index_raster
    axes[1].imshow(raster, cmap=SEQUENTIAL_BLUE)
    axes[1].set_title(f"índice {stages.index.value} (escuro = maior; "
                      f"{np.nanmin(raster):.2f} a {np.nanmax(raster):.2f})", color=INK, fontsize=10)

    # 3. Mask
    axes[2].imshow(np.where(stages.mask[..., None], rgb, rgb * 0.25))
    fallback = "" if stages.method_used is stages.method else f" (fallback {stages.method_used.value})"
    axes[2].set_title(f"máscara: {stages.method.value}{fallback}, "
                      f"{stages.mask.mean():.0%} da imagem", color=INK, fontsize=10)

    # 4. Raw segments
    img = rgb.copy()
    _paint(img, _thick(find_boundaries(stages.raw_labels, mode="inner"), width), "#ffffff")
    n_raw = len(np.unique(stages.raw_labels[stages.raw_labels > 0]))
    axes[3].imshow(img)
    axes[3].set_title(f"{stages.algorithm.value}: {n_raw} segmentos brutos", color=INK, fontsize=10)

    # 5. Classes of the chosen filter (crown filter classes for "none")
    table = stages.classes.get(filter_name, stages.crown.table)
    plot_segment_classes(item.rgb, stages.raw_labels, table, ax=axes[4], thickness=width)
    axes[4].set_title(f"classes ({filter_name if filter_name in stages.classes else 'crown filter'})",
                      color=INK, fontsize=10)

    # 6. Evaluated result: matched segments, unmatched segments, missed crowns
    labels = stages.filtered[filter_name]
    pairs = overlap_pairs(labels, item.gt)
    matches = match_one_to_one(pairs)
    metrics = delineation_metrics(labels, item.gt, pairs=pairs)
    bounds = _thick(find_boundaries(labels, mode="inner"), width)
    matched = np.isin(labels, matches["label"].to_numpy())
    missed = np.zeros(item.gt.image_shape, dtype=bool)
    hit = set(matches["gt_id"])
    for gt_id, crown in enumerate(item.gt.crowns):
        if gt_id not in hit:
            r0, c0, r1, c1 = crown.bbox
            missed[r0:r1, c0:c1] |= find_boundaries(np.pad(crown.mask, 1), mode="inner")[1:-1, 1:-1]
    img = rgb.copy()
    _paint(img, _thick(missed, width), BLUE)
    _paint(img, bounds & ~matched & (labels > 0), ORANGE)
    _paint(img, bounds & matched, AQUA)
    axes[5].imshow(img)
    axes[5].set_title(f"{filter_name}: accuracy {metrics['accuracy']:.0%}, "
                      f"F1 {metrics['f1']:.2f} ({metrics['n_correct']}/{metrics['n_reference']})",
                      color=INK, fontsize=10)
    axes[5].legend(
        handles=[Line2D([], [], color=AQUA, lw=2.5, label="segmento correto (IoU > 0,5)"),
                 Line2D([], [], color=ORANGE, lw=2.5, label="segmento sem correspondência"),
                 Line2D([], [], color=BLUE, lw=2.5, label="copa de referência perdida")],
        loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False, labelcolor=INK, fontsize=9)

    for ax in axes:
        ax.set_axis_off()
    fig.suptitle(f"{item.dataset.value} · {item.image_id} ({item.group})", color=INK, fontsize=12)
    return fig


def plot_metric_heatmaps(
    summary: pd.DataFrame, metric: str, filters: Sequence[str]
) -> plt.Figure:
    """
    One heatmap per filter (small multiples, shared 0-1 scale): index (rows) x
    threshold method (columns), cell = `metric` of `summary` (one dataset, one algorithm).
    """
    filters = [f for f in filters if f in set(summary["filter"])]
    ncols = min(4, len(filters))
    nrows = int(np.ceil(len(filters) / ncols))
    methods = sorted(summary["method"].unique())
    indices = sorted(summary["index"].unique())
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 2.0 + 0.55 * len(indices) * nrows),
                             squeeze=False, constrained_layout=True)
    vmax = 1.0 if summary[metric].max() <= 1 else float(summary[metric].max())
    for ax, name in zip(axes.ravel(), filters):
        grid = (summary[summary["filter"] == name]
                .pivot_table(index="index", columns="method", values=metric)
                .reindex(index=indices, columns=methods))
        im = ax.imshow(grid.to_numpy(float), cmap=SEQUENTIAL_BLUE, vmin=0, vmax=vmax, aspect="auto")
        for (r, c), v in np.ndenumerate(grid.to_numpy(float)):
            if np.isfinite(v):
                ax.text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="#ffffff" if v > 0.55 * vmax else INK)
        ax.set_xticks(range(len(methods)), methods, rotation=60, ha="right", fontsize=8, color=INK)
        ax.set_yticks(range(len(indices)), indices, fontsize=8, color=INK)
        ax.set_title(name, color=INK, fontsize=10)
        for spine in ax.spines.values():
            spine.set_visible(False)
    for ax in axes.ravel()[len(filters):]:
        ax.set_axis_off()
    fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01, label=METRIC_LABELS_PT.get(metric, metric))
    return fig


def plot_filter_comparison(summary: pd.DataFrame, metric: str, filters: Sequence[str]) -> plt.Axes:
    """
    Best configuration (index x method) of each algorithm under each filter: grouped bars,
    one series per algorithm, value printed on each bar.
    """
    filters = [f for f in filters if f in set(summary["filter"])]
    best = summary.sort_values(metric, ascending=False).groupby(["algorithm", "filter"]).head(1)
    algorithms = sorted(best["algorithm"].unique())
    colors = [BLUE, ORANGE, AQUA]
    fig, ax = plt.subplots(figsize=(1.3 * len(filters) + 2, 4.2))
    _style(ax)
    ax.grid(axis="x", visible=False)
    width = 0.8 / len(algorithms)
    x = np.arange(len(filters))
    for i, algorithm in enumerate(algorithms):
        values = (best[best["algorithm"] == algorithm].set_index("filter")[metric]
                  .reindex(filters).to_numpy(float))
        pos = x - 0.4 + width * (i + 0.5)
        ax.bar(pos, values, width=width - 0.03, color=colors[i % 3], label=algorithm,
               edgecolor="#fcfcfb", linewidth=2)
        for p, v in zip(pos, values):
            if np.isfinite(v):
                ax.text(p, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color=INK)
    ax.set_xticks(x, filters, color=INK)
    ax.set_ylabel(METRIC_LABELS_PT.get(metric, metric) + " (melhor configuração)", color=INK)
    ax.legend(title="algoritmo", frameon=False, labelcolor=INK)
    return ax


def plot_mask_vs_delineation(summary: pd.DataFrame) -> plt.Axes:
    """
    Mask recall vs delineation accuracy of every unfiltered configuration: shows whether
    a better vegetation mask actually yields better crowns. One series per algorithm.
    """
    s = summary[summary["filter"] == "none"]
    fig, ax = plt.subplots(figsize=(6, 5))
    _style(ax)
    markers = {"watershed": "o", "slic": "s"}
    for i, (algorithm, g) in enumerate(s.groupby("algorithm")):
        ax.scatter(g["mask_recall"], g["accuracy"], s=46, color=[BLUE, ORANGE][i % 2],
                   marker=markers.get(algorithm, "o"), edgecolor="#fcfcfb", linewidth=1.5,
                   label=algorithm, zorder=3)
    top = s.sort_values("accuracy", ascending=False).head(3)
    for _, row in top.iterrows():
        ax.annotate(f"{row['index']}+{row['method']}", (row["mask_recall"], row["accuracy"]),
                    xytext=(5, 4), textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, max(0.2, float(s["accuracy"].max()) * 1.15))
    ax.set_xlabel("recall da máscara", color=INK)
    ax.set_ylabel("accuracy de delineação (sem filtro)", color=INK)
    ax.legend(title="algoritmo", frameon=False, labelcolor=INK)
    return ax
