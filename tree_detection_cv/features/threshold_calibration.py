"""
Diagnostics for the fixed-threshold crown mask (physical NDVI cut, T = 0).

Commands:

    diagnose     Per-image Otsu threshold and effectiveness (eta) of the NDVI -> CSV.
                 Evidence that per-image thresholds follow each image's distribution.

    sensitivity  Crown mask with T = 0 for several deltas on every image, next to the per-image
                 Otsu mask -> vegetation fractions (CSV) + one panel figure per image.

    indices      NDVI, NGRDI, VARI and ExG side by side, each with its per-image Otsu mask
                 -> Otsu threshold, eta and vegetation fraction per index (CSV) + one figure
                 per image.

Usage:
    python -m tree_detection_cv.features.threshold_calibration diagnose
    python -m tree_detection_cv.features.threshold_calibration sensitivity
    python -m tree_detection_cv.features.threshold_calibration indices
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .crown_mask import PHYSICAL_NDVI_THRESHOLD, compute_crown_mask, physical_thresholds
from .ndvi_mask import ensure_ndvi_float32
from .vegetation_index import VegetationIndex, compute_vegetation_index


def otsu_effectiveness(values: np.ndarray, nbins: int = 256) -> tuple[float, float]:
    """
    Returns (otsu_threshold, eta), eta = between-class variance / total variance in [0, 1].

    Reference values: one Gaussian class 0.637, uniform 0.75, two balanced well-separated
    classes ~0.8. With a small minority class eta stays low even if the classes are
    separated, so eta alone is not a bimodality test.
    """
    values = values[np.isfinite(values)].ravel()
    total_var = values.var()
    if total_var == 0:
        return float(values[0]), 0.0

    hist, edges = np.histogram(values, bins=nbins)
    centers = (edges[:-1] + edges[1:]) / 2
    p = hist / hist.sum()
    w0 = np.cumsum(p)
    w1 = 1 - w0
    m0_sum = np.cumsum(p * centers)
    mu_total = m0_sum[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mu_total * w0 - m0_sum) ** 2 / (w0 * w1)
    between = np.nan_to_num(between[:-1], nan=0.0, posinf=0.0)
    idx = int(np.argmax(between))
    return float(centers[idx]), float(between[idx] / total_var)


def _cli():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from loguru import logger
    import typer

    from ..config import INTERIM_DATA_DIR
    from ..data.dataset import find_paired_record, get_dataset
    from ..types.image_types import ImageTypeEnum, strip_image_type_suffix

    app = typer.Typer()
    default_out_dir = INTERIM_DATA_DIR / "calibration"

    def load_ndvi(record) -> np.ndarray:
        ndvi = find_paired_record(record, ImageTypeEnum.NDVI).load()
        return np.squeeze(ensure_ndvi_float32(ndvi))

    @app.command()
    def diagnose(out_dir: Path = typer.Option(default_out_dir)) -> None:
        """Otsu threshold and effectiveness (eta) of the NDVI of every manifest image."""
        rows = []
        for record in get_dataset(image_type=ImageTypeEnum.RGB):
            ndvi = load_ndvi(record)
            t_otsu, eta = otsu_effectiveness(ndvi)
            rows.append({
                "image": strip_image_type_suffix(record.file_name),
                "scene_type": record.scene_type,
                "otsu_threshold": t_otsu,
                "eta": eta,
                "ndvi_p05": float(np.percentile(ndvi, 5)),
                "ndvi_p50": float(np.percentile(ndvi, 50)),
                "ndvi_p95": float(np.percentile(ndvi, 95)),
            })
        df = pd.DataFrame(rows)
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "otsu_diagnostics.csv", index=False)
        logger.info(f"\n{df.groupby('scene_type')[['otsu_threshold', 'eta']].describe().round(3)}")
        logger.success(f"Saved {out_dir / 'otsu_diagnostics.csv'}")

    @app.command()
    def sensitivity(
        out_dir: Path = typer.Option(default_out_dir),
        deltas: list[float] = typer.Option([0.0, 0.025, 0.05, 0.075, 0.1], "--delta"),
        window: int = typer.Option(151),
    ) -> None:
        """Crown mask (T = 0) for several deltas vs per-image Otsu: CSV + panel per image."""
        fig_dir = out_dir / "sensitivity"
        fig_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for record in get_dataset(image_type=ImageTypeEnum.RGB):
            stem = strip_image_type_suffix(record.file_name)
            rgb = record.load()
            ndvi = load_ndvi(record)

            otsu_mask = ndvi > otsu_effectiveness(ndvi)[0]
            panels = [("RGB", rgb), ("Otsu por imagem", otsu_mask)]
            rows.append({"image": stem, "scene_type": record.scene_type, "variant": "otsu",
                         "vegetation_fraction": float(otsu_mask.mean())})

            for d in deltas:
                mask = compute_crown_mask(ndvi, physical_thresholds(d), window=window, keep_stages=False).mask
                panels.append((f"T = {PHYSICAL_NDVI_THRESHOLD}, delta = {d}", mask))
                rows.append({"image": stem, "scene_type": record.scene_type, "variant": f"delta={d}",
                             "vegetation_fraction": float(mask.mean())})

            fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.6), facecolor="0.85")
            for ax, (title, img) in zip(axes, panels):
                ax.imshow(img, cmap=None if img.ndim == 3 else "gray", vmin=None if img.ndim == 3 else 0,
                          vmax=None if img.ndim == 3 else 1)
                ax.set_title(title, fontsize=8)
                ax.axis("off")
            fig.suptitle(f"{stem} ({record.scene_type})", fontsize=10)
            fig.tight_layout()
            fig.savefig(fig_dir / f"{stem}.png", dpi=110, facecolor=fig.get_facecolor())
            plt.close(fig)

        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "sensitivity.csv", index=False)
        summary = df.pivot_table(index="scene_type", columns="variant",
                                 values="vegetation_fraction", aggfunc="mean")
        logger.info(f"\nMean vegetation fraction:\n{summary.round(3).to_string()}")
        logger.success(f"Saved {out_dir / 'sensitivity.csv'} and panels in {fig_dir}")

    @app.command()
    def indices(
        out_dir: Path = typer.Option(INTERIM_DATA_DIR / "indices"),
        index: list[VegetationIndex] = typer.Option(list(VegetationIndex), "--index"),
    ) -> None:
        """Each vegetation index with its per-image Otsu mask: CSV + one figure per image."""
        fig_dir = out_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        for record in get_dataset(image_type=ImageTypeEnum.RGB):
            stem = strip_image_type_suffix(record.file_name)
            rgb = record.load()
            ndvi = find_paired_record(record, ImageTypeEnum.NDVI).load()

            fig, axes = plt.subplots(2, len(index) + 1, figsize=(3.2 * (len(index) + 1), 6.6),
                                     facecolor="0.85")
            axes[0, 0].imshow(rgb)
            axes[0, 0].set_title("RGB", fontsize=8)
            for ax in axes.flat:
                ax.axis("off")

            for col, idx in enumerate(index, start=1):
                vi = compute_vegetation_index(idx, rgb, ndvi)
                t_otsu, eta = otsu_effectiveness(vi)
                mask = vi > t_otsu
                rows.append({"image": stem, "scene_type": record.scene_type, "index": idx.value,
                             "otsu_threshold": t_otsu, "eta": eta,
                             "vegetation_fraction": float(mask.mean())})

                # Robust colour limits: the indices have different ranges
                lo, hi = np.percentile(vi, [2, 98])
                axes[0, col].imshow(vi, cmap="RdYlGn", vmin=lo, vmax=hi)
                axes[0, col].set_title(idx.value.upper(), fontsize=8)
                axes[1, col].imshow(mask, cmap="gray", vmin=0, vmax=1)
                axes[1, col].set_title(f"Otsu t = {t_otsu:.3f}", fontsize=8)

            fig.suptitle(f"{stem} ({record.scene_type})", fontsize=10)
            fig.tight_layout()
            fig.savefig(fig_dir / f"{stem}.png", dpi=110, facecolor=fig.get_facecolor())
            plt.close(fig)

        df = pd.DataFrame(rows)
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "indices_otsu.csv", index=False)
        summary = df.pivot_table(index="scene_type", columns="index",
                                 values="vegetation_fraction", aggfunc="mean")
        logger.info(f"\nMean vegetation fraction (per-image Otsu):\n{summary.round(3).to_string()}")
        logger.success(f"Saved {out_dir / 'indices_otsu.csv'} and figures in {fig_dir}")

    return app


if __name__ == "__main__":
    _cli()()