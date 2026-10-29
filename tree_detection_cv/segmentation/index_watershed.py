"""
Watershed segmentation side by side for different vegetation indices.

Every index goes through exactly the same pipeline (`segment_watershed` with the same
parameters); only the raster used for the vegetation mask changes:

    NDVI   drone raster (NIR)
    NGRDI  (G - R) / (G + R)
    VARI   (G - R) / (G + R - B)
    ExG    2g - r - b

The first column is always the CURRENT pipeline, untouched (NDVI, config threshold methods,
grayscale step), as the reference.

For the four indices the vegetation mask threshold is Otsu (`threshold_minimum` fails on the RGB
indices), and by default the mask goes STRAIGHT into the watershed ("single cut"). `--gray`
keeps the grayscale threshold after the index mask, as in `segment_watershed` (double cut).

Outputs in data/interim/index_watershed/:
    figures/{image}.png   row 1: mask given to the watershed, row 2: crowns (colour = label)
    metrics.csv           one row per image x variant; `segmented_fraction` = share of the
                          watershed input that received a label (the rest had no marker)

Indicator without ground truth: `segments_ndvi_below_0` is the fraction of segments whose mean
NDVI is negative (NIR says "not vegetation"). For the RGB indices it is an independent check
of how many segments landed on soil/road; for NDVI it is ~0 by construction.

Usage:
    python -m tree_detection_cv.segmentation.index_watershed
    python -m tree_detection_cv.segmentation.index_watershed --image 0131 --image 0137 --image 0218
    python -m tree_detection_cv.segmentation.index_watershed --gray --out-dir data/interim/index_watershed_gray
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed


def watershed_core(mask: np.ndarray, min_distance: int) -> tuple[np.ndarray, int]:
    """Same core as `segment_watershed`: EDT -> peak_local_max markers -> watershed inside the mask."""
    distance = ndi.distance_transform_edt(mask)
    coords = peak_local_max(distance, footprint=np.ones((3, 3)), labels=mask.astype(np.int32),
                            min_distance=min_distance)
    markers_mask = np.zeros(mask.shape, dtype=bool)
    markers_mask[tuple(coords.T)] = True
    markers, _ = ndi.label(markers_mask)
    return watershed(-distance, markers, mask=mask), len(coords)


def segment_stats(labels: np.ndarray, ndvi: np.ndarray) -> dict:
    ids = np.unique(labels)
    ids = ids[ids > 0]
    if ids.size == 0:
        return {"n_segments": 0, "median_area_px": 0.0, "segments_ndvi_below_0": np.nan}
    areas = ndi.sum(np.ones_like(labels), labels, ids)
    mean_ndvi = np.asarray(ndi.mean(ndvi, labels, ids))
    return {
        "n_segments": int(ids.size),
        "median_area_px": float(np.median(areas)),
        "segments_ndvi_below_0": float((mean_ndvi < 0).mean()),
    }


def _cli():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from loguru import logger
    from skimage.segmentation import mark_boundaries
    import typer

    from skimage.color import label2rgb

    from ..config import INTERIM_DATA_DIR, NDVI_MASK_MIN_OBJECT_SIZE, WATERSHED_MIN_DISTANCE
    from ..data.dataset import find_paired_record, get_dataset
    from ..features.index_tests import exg, index_raster_to_float, ngrdi, rgb_channels, to_shape, vari
    from ..features.ndvi_mask import compute_ndvi_mask
    from ..types.image_types import ImageTypeEnum, strip_image_type_suffix
    from ..types.threshold_methods import ThresholdMethod
    from .watershed import segment_watershed

    app = typer.Typer()

    def single_cut(rgb, vi, min_distance):
        """Index mask (Otsu) straight into the watershed: no grayscale threshold afterwards."""
        veg = compute_ndvi_mask(vi, method=ThresholdMethod.OTSU, min_object_size=NDVI_MASK_MIN_OBJECT_SIZE)
        labels, n_markers = watershed_core(veg.mask, min_distance)
        return SimpleNamespace(labels=labels, n_markers=n_markers, ndvi_mask=veg.mask, binary_mask=veg.mask,
                               ndvi_threshold=veg.threshold)

    @app.command()
    def main(
        out_dir: Path = typer.Option(INTERIM_DATA_DIR / "index_watershed"),
        image: list[str] = typer.Option([], help="Substring of image names to process (repeatable). Empty = all."),
        sigma: float = typer.Option(1.0, help="Gaussian smoothing applied equally to the four indices (0 = none)."),
        gray: bool = typer.Option(False, "--gray/--no-gray",
                                  help="Keep the grayscale threshold after the index mask (double cut)."),
        min_distance: int = typer.Option(WATERSHED_MIN_DISTANCE, help="peak_local_max min_distance."),
    ) -> None:
        fig_dir = out_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        rows = []
        mode = "Otsu + cinza" if gray else "Otsu, corte único"

        for record in get_dataset(image_type=ImageTypeEnum.RGB):
            stem = strip_image_type_suffix(record.file_name)
            if image and not any(s in stem for s in image):
                continue
            scene = getattr(record, "scene_type", None)
            rgb = np.asarray(record.load())[..., :3]
            r, g, b = rgb_channels(rgb)
            ndvi_raw = find_paired_record(record, ImageTypeEnum.NDVI).load()
            ndvi = to_shape(index_raster_to_float(ndvi_raw), r.shape)

            indices = {"NDVI": ndvi, "NGRDI": ngrdi(r, g, b), "VARI": vari(r, g, b), "ExG": exg(r, g, b)}
            if sigma > 0:
                indices = {k: ndi.gaussian_filter(v, sigma) for k, v in indices.items()}

            # Reference: the current pipeline exactly as configured (NDVI, config methods, grayscale step)
            runs = {"Atual (NDVI, config)": lambda: segment_watershed(rgb, ndvi_raw, min_distance=min_distance)}
            for name, vi in indices.items():
                vi = vi.astype(np.float32)
                if gray:
                    runs[name] = lambda vi=vi: segment_watershed(rgb, vi, ndvi_method=ThresholdMethod.OTSU,
                                                                 min_distance=min_distance)
                else:
                    runs[name] = lambda vi=vi: single_cut(rgb, vi, min_distance)

            results = {}
            for name, run in runs.items():
                try:
                    res = run()
                except ValueError as err:  # empty mask
                    logger.warning(f"{stem} {name}: {err}")
                    res = None
                results[name] = res
                stats = segment_stats(res.labels, ndvi) if res is not None else {}
                rows.append({
                    "image": stem, "scene_type": scene, "variant": name,
                    "mode": "config + cinza" if name.startswith("Atual") else mode,
                    "mask_threshold": getattr(res, "ndvi_threshold", np.nan),
                    "vegetation_fraction": float(res.ndvi_mask.mean()) if res is not None else np.nan,
                    "watershed_input_fraction": float(res.binary_mask.mean()) if res is not None else np.nan,
                    # share of the watershed input that received a crown label (rest had no marker)
                    "segmented_fraction": float((res.labels > 0).sum() / max(res.binary_mask.sum(), 1))
                    if res is not None else np.nan,
                    "n_markers": getattr(res, "n_markers", np.nan),
                    **stats,
                })

            fig, axes = plt.subplots(2, len(runs) + 1, figsize=(3.4 * (len(runs) + 1), 8.4), facecolor="0.85")
            for ax in axes.flat:
                ax.axis("off")
            axes[0, 0].imshow(rgb)
            axes[0, 0].set_title("RGB", fontsize=8)
            for col, (name, res) in enumerate(results.items(), start=1):
                if res is None:
                    axes[0, col].set_title(f"{name}: máscara vazia", fontsize=8)
                    continue
                st = segment_stats(res.labels, ndvi)
                covered = (res.labels > 0).sum() / max(res.binary_mask.sum(), 1)
                axes[0, col].imshow(res.binary_mask, cmap="gray", vmin=0, vmax=1)
                axes[0, col].set_title(f"{name}\nentrada do watershed (t={res.ndvi_threshold:.3f})", fontsize=8)
                overlay = label2rgb(res.labels, image=rgb, bg_label=0, alpha=0.35)
                axes[1, col].imshow(mark_boundaries(overlay, res.labels, color=(1, 1, 0)))
                axes[1, col].set_title(f"{st['n_segments']} copas, {covered:.0%} da máscara rotulada\n"
                                       f"NDVI<0 em {st['segments_ndvi_below_0']:.0%} das copas", fontsize=8)
            fig.suptitle(f"{stem} ({scene}) — watershed por índice [{mode}, min_distance={min_distance}]",
                         fontsize=10)
            fig.tight_layout(h_pad=3.5, rect=(0, 0, 1, 0.95))
            fig.savefig(fig_dir / f"{stem}.png", dpi=110, facecolor=fig.get_facecolor())
            plt.close(fig)
            logger.info(f"{stem}: done")

        df = pd.DataFrame(rows)
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / "metrics.csv", index=False)
        if not df.empty:
            pd.set_option("display.width", 200)
            cols = ["n_segments", "median_area_px", "watershed_input_fraction", "segmented_fraction",
                    "segments_ndvi_below_0"]
            logger.info("\nMean per variant and scene type:\n"
                        + df.groupby(["scene_type", "variant"])[cols].mean().round(3).to_string())
        logger.success(f"Saved {out_dir / 'metrics.csv'} and figures in {fig_dir}")

    return app


if __name__ == "__main__":
    _cli()()