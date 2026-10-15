"""
Recall-oriented evaluation of vegetation index + threshold + watershed on the IDTReeS
field-delineated tree crowns (NEON sites MLBS and OSBS, 10 cm RGB tiles of 20 m x 20 m).

Only part of the trees of each plot were delineated in the field, so a segment without a
polygon is not necessarily a false positive: PRECISION CANNOT BE MEASURED here. For every
delineated crown the script measures:

    mask_recall    fraction of the crown pixels inside the vegetation mask (stage 1)
    best_iou       IoU between the crown and its 1:1 matched segment (Hungarian on IoU)
    matched_04     matched IoU >= 0.4 (NeonTreeEvaluation threshold)
    matched_05     matched IoU >= 0.5
    n_fragments    segments covering >= 10% of the crown (over-segmentation)
    merged         the matched segment also covers >= 50% of another delineated crown

Factors:
    index       NGRDI, VARI, ExG (project implementations in features/vegetation_index.py)
    threshold   global skimage methods (via features/thresholding.py) + fixed 0 for the ratio
                indices NGRDI and VARI (G > R), which has a physical reading; ExG has none
    surface     gray     = flood the inverted grayscale (as segment_watershed)
                distance = flood the inverted distance transform (as index_watershed)
    min_distance  peak_local_max min_distance, given in metres and converted with the GSD

Black pixels (R = G = B = 0) are no-data: they are left out of the thresholds and masks.
Crowns with less than --min-inside of their area inside the tile (edge crowns) are excluded.

Outputs in data/interim/idtrees_eval/:
    crowns.csv     one row per crown x configuration
    per_image.csv  metrics per image x configuration (dispersion, paired tests)
    summary.csv    metrics per configuration, per site and for all sites
    figures/       optional panels for the best configuration (--figures N)

Usage:
    python -m tree_detection_cv.segmentation.evaluate_idtrees
    python -m tree_detection_cv.segmentation.evaluate_idtrees --site OSBS --figures 6
    python -m tree_detection_cv.segmentation.evaluate_idtrees --index ngrdi --min-distance-m 1.5
    python -m tree_detection_cv.segmentation.evaluate_idtrees --images-file subset.txt --out-dir data/interim/idtrees_subset
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

from .eval_masks import (
    ALL_INDICES,
    FIXED_ZERO_INDICES,
    GLOBAL_THRESHOLDS,
    read_red_nir,
    remove_small_components,
    vegetation_masks,
)

IOU_THRESHOLDS = (0.4, 0.5)
FRAGMENT_SHARE = 0.10   # a segment counts as a fragment of a crown if it covers >= 10% of it
MERGE_SHARE = 0.50      # a matched segment "merges" crowns if it covers >= 50% of another one


# ══════════════════════════════════════════════════════════════════════════════
# Core (no I/O)
# ══════════════════════════════════════════════════════════════════════════════


def run_watershed(mask: np.ndarray, gray: np.ndarray, surface: str, min_distance_px: int) -> np.ndarray:
    """EDT peaks as markers (as segment_watershed), flooding either -gray or -distance inside the mask."""
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed

    if not mask.any():
        return np.zeros(mask.shape, dtype=np.int32)
    distance = ndi.distance_transform_edt(mask)
    coords = peak_local_max(distance, footprint=np.ones((3, 3)), labels=mask.astype(np.int32),
                            min_distance=max(int(min_distance_px), 1))
    peaks = np.zeros(mask.shape, dtype=bool)
    peaks[tuple(coords.T)] = True
    markers, _ = ndi.label(peaks)
    elevation = -gray if surface == "gray" else -distance
    return watershed(elevation, markers, mask=mask).astype(np.int32)


def evaluate_crowns(labels: np.ndarray, crowns: list[np.ndarray], veg_mask: np.ndarray) -> list[dict]:
    """Per-crown metrics; segments and crowns are matched 1:1 by maximising IoU."""
    n_seg = int(labels.max())
    seg_size = np.bincount(labels.ravel(), minlength=n_seg + 1).astype(float)
    areas = np.array([c.sum() for c in crowns], dtype=float)
    inter = np.zeros((len(crowns), n_seg + 1))
    for i, crown in enumerate(crowns):
        inter[i] = np.bincount(labels[crown], minlength=n_seg + 1)
    inter[:, 0] = 0  # background is not a segment

    union = areas[:, None] + seg_size[None, :] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)[:, 1:]

    matched_seg = np.full(len(crowns), -1)
    best_iou = np.zeros(len(crowns))
    if n_seg:
        rows, cols = linear_sum_assignment(-iou)
        for r, c in zip(rows, cols):
            if iou[r, c] > 0:
                matched_seg[r], best_iou[r] = c, iou[r, c]

    covered = inter[:, 1:] / areas[:, None]  # share of crown i covered by segment j
    results = []
    for i, crown in enumerate(crowns):
        j = matched_seg[i]
        merged = False
        if j >= 0:
            others = np.delete(covered[:, j], i)
            merged = bool((others >= MERGE_SHARE).any())
        results.append({
            "crown_px": int(areas[i]),
            "mask_recall": float(veg_mask[crown].mean()),
            "best_iou": float(best_iou[i]),
            **{f"matched_{int(t * 10):02d}": bool(best_iou[i] >= t) for t in IOU_THRESHOLDS},
            "n_fragments": int((covered[i] >= FRAGMENT_SHARE).sum()),
            "merged": merged,
        })
    return results


@dataclass
class Tile:
    name: str
    site: str
    rgb: np.ndarray
    valid: np.ndarray
    gsd: float
    crowns: list[np.ndarray]
    crown_ids: list[str]


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════


def _cli():
    import matplotlib

    matplotlib.use("Agg")
    import geopandas as gpd
    from loguru import logger
    import pandas as pd
    import rasterio
    from rasterio.features import rasterize
    from skimage.color import rgb2gray
    import typer

    from ..config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR

    app = typer.Typer()

    def load_crowns(idtrees_dir: Path) -> gpd.GeoDataFrame:
        shapes = sorted((idtrees_dir / "ITC").glob("*.shp"))
        if not shapes:
            raise typer.BadParameter(f"No shapefiles in {idtrees_dir / 'ITC'}")
        gdf = pd.concat([gpd.read_file(p) for p in shapes], ignore_index=True)
        link = pd.read_csv(idtrees_dir / "Field" / "itc_rsFile.csv")
        key = "indvdID" if "indvdID" in gdf.columns and "indvdID" in link.columns else "id"
        gdf = gpd.GeoDataFrame(gdf.merge(link[[key, "rsFile"]], on=key, how="inner"), crs=gdf.crs)
        gdf["site"] = gdf["rsFile"].str.split("_").str[0]
        gdf["crown_id"] = gdf[key].astype(str)
        return gdf

    def load_tile(path: Path, crowns: gpd.GeoDataFrame, min_inside: float, min_crown_px: int) -> Tile:
        with rasterio.open(path) as src:
            rgb = np.moveaxis(src.read([1, 2, 3]), 0, -1)
            transform, crs, shape, gsd = src.transform, src.crs, (src.height, src.width), abs(src.res[0])
        if crowns.crs is not None and crs is not None and crowns.crs != crs:
            crowns = crowns.to_crs(crs)
        masks, ids = [], []
        for row in crowns.itertuples(index=False):
            m = rasterize([(row.geometry, 1)], out_shape=shape, transform=transform, fill=0,
                          dtype="uint8").astype(bool)
            full_px = row.geometry.area / gsd**2
            if m.sum() >= min_crown_px and full_px > 0 and m.sum() / full_px >= min_inside:
                masks.append(m)
                ids.append(row.crown_id)
        return Tile(name=path.stem, site=path.stem.split("_")[0], rgb=rgb,
                    valid=rgb.sum(axis=-1) > 0, gsd=gsd, crowns=masks, crown_ids=ids)

    def summarize(crowns_df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
        return crowns_df.groupby(by, dropna=False).agg(
            crowns=("best_iou", "size"),
            recall_04=("matched_04", "mean"),
            recall_05=("matched_05", "mean"),
            mean_iou=("best_iou", "mean"),
            median_iou=("best_iou", "median"),
            mask_recall=("mask_recall", "mean"),
            fragments=("n_fragments", "mean"),
            merged=("merged", "mean"),
        ).reset_index()

    @app.command()
    def main(
        idtrees_dir: Path = typer.Option(EXTERNAL_DATA_DIR / "idtrees" / "train"),
        out_dir: Path = typer.Option(INTERIM_DATA_DIR / "idtrees_eval"),
        site: list[str] = typer.Option([], "--site", help="MLBS and/or OSBS (repeatable). Empty = both."),
        image: list[str] = typer.Option([], "--image", help="Tile names, e.g. OSBS_12 (repeatable). Empty = all."),
        images_file: Path | None = typer.Option(None, help="Text file with one tile name per line."),
        index: list[str] = typer.Option(list(ALL_INDICES), "--index", help="ndvi, ngrdi, vari, exg."),
        threshold: list[str] = typer.Option(list(GLOBAL_THRESHOLDS), "--threshold", help="Global methods."),
        local_method: list[str] = typer.Option(["local"], "--local-method", help="local, sauvola, niblack ('none' = off)."),
        local_window_m: list[float] = typer.Option([10.0], "--local-window-m", help="Local window side, in metres."),
        hsi_red_band: int | None = typer.Option(None, help="1-based HSI band for red (~650 nm). Default: from metadata."),
        hsi_nir_band: int | None = typer.Option(None, help="1-based HSI band for NIR (~860 nm). Default: from metadata."),
        surface: list[str] = typer.Option(["gray", "distance"], "--surface", help="gray and/or distance."),
        min_distance_m: list[float] = typer.Option([1.0, 2.0, 3.0], "--min-distance-m"),
        sigma: float = typer.Option(1.0, help="Gaussian smoothing of the index, in px (0 = none)."),
        min_object_m2: float = typer.Option(1.0, help="Mask components smaller than this are removed."),
        min_inside: float = typer.Option(0.5, help="Min. share of a crown inside the tile to be evaluated."),
        max_images: int = typer.Option(0, help="Process only the first N images (0 = all)."),
        figures: int = typer.Option(0, help="Panels for the best configuration on N images."),
    ) -> None:
        crowns_gdf = load_crowns(idtrees_dir)
        if site:
            crowns_gdf = crowns_gdf[crowns_gdf["site"].isin([s.upper() for s in site])]
        rgb_dir = idtrees_dir / "RemoteSensing" / "RGB"
        names = sorted(crowns_gdf["rsFile"].unique())
        wanted = {Path(n).stem for n in image}
        if images_file is not None:
            wanted |= {line.strip().removesuffix(".tif") for line in images_file.read_text().splitlines() if line.strip()}
        if wanted:
            names = [n for n in names if Path(n).stem in wanted]
            missing = wanted - {Path(n).stem for n in names}
            if missing:
                logger.warning(f"Tiles not found: {sorted(missing)}")
        if max_images:
            names = names[:max_images]
        local_method = [m for m in local_method if m.lower() != "none"]
        logger.info(f"{len(crowns_gdf)} crowns in {len(names)} images; indices={index}, thresholds={threshold}, "
                    f"local={local_method} x {local_window_m} m, surfaces={surface}, min_distance_m={min_distance_m}")
        hsi_dir = idtrees_dir / "RemoteSensing" / "HSI"

        def masks_of(tile, indices):
            nir_red = None
            if "ndvi" in indices:
                try:
                    nir_red = read_red_nir(hsi_dir / f"{tile.name}.tif", hsi_red_band, hsi_nir_band,
                                           tile.rgb.shape[:2])
                except Exception as exc:
                    logger.warning(f"{tile.name}: NDVI skipped ({exc})")
                    indices = [i for i in indices if i != "ndvi"]
            yield from vegetation_masks(tile.rgb, tile.valid, tile.gsd, indices, threshold, local_method,
                                        local_window_m, sigma=sigma, min_object_m2=min_object_m2,
                                        nir_red=nir_red, log=logger)

        rows, tiles = [], {}
        for file_name in names:
            path = rgb_dir / file_name
            if not path.exists():
                logger.warning(f"{path} not found; skipping")
                continue
            tile = load_tile(path, crowns_gdf[crowns_gdf["rsFile"] == file_name], min_inside,
                             min_crown_px=20)
            if not tile.crowns:
                continue
            tiles[tile.name] = tile
            gray = rgb2gray(tile.rgb)
            for idx, thr, t, mask in masks_of(tile, index):
                for surf in surface:
                    for md in min_distance_m:
                        labels = run_watershed(mask, gray, surf, int(round(md / tile.gsd)))
                        for crown_id, metrics in zip(tile.crown_ids,
                                                     evaluate_crowns(labels, tile.crowns, mask)):
                            rows.append({"image": tile.name, "site": tile.site, "crown_id": crown_id,
                                         "index": idx, "threshold": thr, "threshold_value": t,
                                         "surface": surf, "min_distance_m": md, **metrics})
            logger.info(f"{tile.name}: {len(tile.crowns)} crowns evaluated")

        if not rows:
            logger.error("Nothing evaluated; check the paths and --site.")
            raise typer.Exit(1)

        out_dir.mkdir(parents=True, exist_ok=True)
        crowns_df = pd.DataFrame(rows)
        config = ["index", "threshold", "surface", "min_distance_m"]
        crowns_df.to_csv(out_dir / "crowns.csv", index=False)
        summarize(crowns_df, ["image", "site", *config]).to_csv(out_dir / "per_image.csv", index=False)
        summary = pd.concat([summarize(crowns_df, ["site", *config]),
                             summarize(crowns_df, config).assign(site="ALL")], ignore_index=True)
        summary.to_csv(out_dir / "summary.csv", index=False)

        pd.set_option("display.width", 220)
        overall = summary[summary["site"] == "ALL"].sort_values("recall_05", ascending=False)
        logger.info("\nTop 15 configurations, all sites (recall only: precision is not measurable):\n"
                    + overall.head(15).round(3).to_string(index=False))
        by_index = summarize(crowns_df, ["site", "index", "threshold"]).pivot_table(
            index=["index", "threshold"], columns="site", values="mask_recall")
        logger.info("\nStage 1 - mean mask recall inside the crowns (independent of the watershed):\n"
                    + by_index.round(3).to_string())
        logger.success(f"Saved crowns.csv, per_image.csv and summary.csv in {out_dir}")

        if figures:
            import matplotlib.pyplot as plt
            from skimage.segmentation import find_boundaries, mark_boundaries

            best = overall.iloc[0]
            fig_dir = out_dir / "figures"
            fig_dir.mkdir(exist_ok=True)
            for tile in list(tiles.values())[:figures]:
                masks = {(i, th): m for i, th, _, m in masks_of(tile, [best["index"]])}
                mask = masks.get((best["index"], best["threshold"]))
                if mask is None:
                    continue
                labels = run_watershed(mask, rgb2gray(tile.rgb), best["surface"],
                                       int(round(best["min_distance_m"] / tile.gsd)))
                gt = np.zeros(mask.shape, dtype=np.int32)
                for k, c in enumerate(tile.crowns, start=1):
                    gt[c] = k
                fig, axes = plt.subplots(1, 3, figsize=(10, 3.6))
                axes[0].imshow(mark_boundaries(tile.rgb, gt, color=(1, 1, 0)))
                axes[0].set_title("RGB + copas de campo", fontsize=8)
                axes[1].imshow(mask, cmap="gray")
                axes[1].set_title(f"máscara {best['index']} / {best['threshold']}", fontsize=8)
                overlay = mark_boundaries(tile.rgb, labels, color=(1, 0, 0))
                overlay[find_boundaries(gt)] = (1, 1, 0)
                axes[2].imshow(overlay)
                axes[2].set_title(f"watershed {best['surface']}, md={best['min_distance_m']} m "
                                  "(vermelho) x campo (amarelo)", fontsize=8)
                for ax in axes:
                    ax.axis("off")
                fig.tight_layout()
                fig.savefig(fig_dir / f"{tile.name}.png", dpi=120)
                plt.close(fig)
            logger.success(f"Figures for the best configuration in {fig_dir}")

    return app


if __name__ == "__main__":
    _cli()()