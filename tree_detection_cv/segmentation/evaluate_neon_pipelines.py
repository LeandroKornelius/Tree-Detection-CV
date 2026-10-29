"""
Runs the two TCC pipelines -- the ORIGINAL watershed (segmentation/watershed.py) and the SLIC of
the SLIC_v23 notebook -- on the NEON / IDTReeS tiles, with the four indices: NDVI (red and NIR
from the NEON hyperspectral tile), NGRDI, VARI and ExG. It is the only dataset of the project with
a NIR band, so it is where NDVI can be compared with the RGB indices.

Pipelines (as evaluate_kakadu / evaluate_slic_oamtcd; nothing re-implemented)
    watershed  index -> segment_watershed (threshold method, min_distance, min_object_size)
               -> area protocols
    slic       index -> v23 mask -> SLIC (compactness 10, sigma 0.5) -> fusion
               ('nenhum' | 'fronteira' | 'restrita') -> area protocols

NDVI. The HSI tile (1 m) is resampled bilinearly to the RGB grid (10 cm): the NDVI mask is a
1 m mask, much coarser than the RGB-index masks. The HSI files carry no wavelengths: find the
bands first with check_hsi_bands and pass --hsi-red-band / --hsi-nir-band.

Scale. Tiles are 200 x 200 px at 10 cm (20 m x 20 m), and the config values are drone pixels:
    literal  as written (min_distance 80 px = 8 m: a few markers per tile; SLIC n = 300 per
             1000 x 1000 px -> 12 superpixels on a NEON tile)
    drone    rescaled to the same size on the ground with --drone-gsd-cm (default 1.0; factor
             0.1: min_distance 8 px = 0.8 m, areas x 0.01, SLIC n x 100)

Partial ground truth. Only some trees of each plot were delineated in the field, so PRECISION
CANNOT BE MEASURED. Per delineated crown (as evaluate_idtrees): 1:1 matching on IoU,
recall at IoU 0.4 / 0.5, best_iou (IoU of the matched segment), mask_recall (share of the crown
inside the mask), n_fragments (segments covering >= 10 % of the crown), merged (the matched
segment also covers >= 50 % of another crown). Area protocols can only lower the recall here;
they are reported for completeness.

Outputs in data/interim/neon_pipelines/: crowns.csv (one row per crown x configuration) and
summary.csv (per site and ALL).

Usage:
    python -m tree_detection_cv.segmentation.check_hsi_bands data/external/idtrees/train/RemoteSensing/HSI/MLBS_1.tif
    python -m tree_detection_cv.segmentation.evaluate_neon_pipelines --hsi-red-band 56 --hsi-nir-band 81
    python -m tree_detection_cv.segmentation.evaluate_neon_pipelines --index ngrdi --index vari --index exg
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .evaluate_idtrees import evaluate_crowns
from .evaluate_slic_oamtcd import (
    FUSIONS_V23,
    SLIC_COMPACTNESS,
    SLIC_SIGMA,
    index_v23,
    mask_v23,
    normalize_band,
    rgb_v23,
)

SLIC_N_SEGMENTS = 300  # SLIC_v23, per 1000 x 1000 drone tile


def ndvi_from(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    nir, red = nir.astype(np.float32), red.astype(np.float32)
    den = nir + red
    return np.divide(nir - red, den, out=np.zeros_like(den), where=den != 0)


def _cli():
    import time

    import matplotlib

    matplotlib.use("Agg")
    import geopandas as gpd
    from loguru import logger
    import pandas as pd
    import rasterio
    from rasterio.features import rasterize
    from skimage.segmentation import relabel_sequential
    from skimage.segmentation import slic as skimage_slic
    import typer

    from .. import config
    from ..config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR
    from ..types.area_protocol import DEFAULT_AREA_PROTOCOLS
    from ..types.threshold_methods import ThresholdMethod
    from .eval_masks import compute_index, read_red_nir
    from .filter_by_protocol import filter_by_area
    from .fusion import merge_segments
    from .watershed import segment_watershed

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
        return gdf

    def load_tile(path: Path, crowns: gpd.GeoDataFrame, min_inside: float):
        with rasterio.open(path) as src:
            rgb = np.moveaxis(src.read([1, 2, 3]), 0, -1)
            transform, crs, shape, gsd = src.transform, src.crs, (src.height, src.width), abs(src.res[0])
        if crowns.crs is not None and crs is not None and crowns.crs != crs:
            crowns = crowns.to_crs(crs)
        masks = []
        for geom in crowns.geometry:
            m = rasterize([(geom, 1)], out_shape=shape, transform=transform, fill=0, dtype="uint8").astype(bool)
            full_px = geom.area / gsd**2
            if m.sum() >= 20 and full_px > 0 and m.sum() / full_px >= min_inside:
                masks.append(m)
        return rgb, gsd, masks

    base_local = {name: getattr(config, name) for name in
                  ("THRESHOLD_LOCAL", "THRESHOLD_NIBLACK", "THRESHOLD_SAUVOLA") if hasattr(config, name)}

    def apply_scale(s: float) -> None:
        for name, base in base_local.items():
            fields = getattr(type(base), "model_fields", {})
            key = "block_size" if "block_size" in fields else "window_size" if "window_size" in fields else None
            if key is not None:
                n = max(3, int(round(getattr(base, key) * s)))
                setattr(config, name, base.model_copy(update={key: n if n % 2 else n + 1}))

    @app.command()
    def main(
        idtrees_dir: Path = typer.Option(EXTERNAL_DATA_DIR / "idtrees" / "train"),
        out_dir: Path = typer.Option(INTERIM_DATA_DIR / "neon_pipelines"),
        index: list[str] = typer.Option(["ndvi", "ngrdi", "vari", "exg"], "--index"),
        method: list[str] = typer.Option(["otsu", "local"], "--method", help="Watershed threshold method(s)."),
        fusion: list[str] = typer.Option(["nenhum", "fronteira", "restrita"], "--fusion"),
        hsi_red_band: int | None = typer.Option(None, help="1-based HSI band for red (see check_hsi_bands)."),
        hsi_nir_band: int | None = typer.Option(None, help="1-based HSI band for NIR (see check_hsi_bands)."),
        drone_gsd_cm: float = typer.Option(1.0, help="Drone GSD for the 'drone' scale (0 = literal only)."),
        site: list[str] = typer.Option([], "--site", help="MLBS and/or OSBS. Empty = both."),
        max_images: int = typer.Option(0, help="Only the first N tiles (0 = all)."),
        min_inside: float = typer.Option(0.5, help="Min. share of a crown inside the tile."),
        max_segments: int = typer.Option(6000),
    ) -> None:
        bad = [f for f in fusion if f not in FUSIONS_V23]
        if bad:
            raise typer.BadParameter(f"unknown fusion {bad}; options: {list(FUSIONS_V23)}")
        index = [i.lower() for i in index]
        if "ndvi" in index and (hsi_red_band is None or hsi_nir_band is None):
            raise typer.BadParameter("NDVI needs --hsi-red-band and --hsi-nir-band (run check_hsi_bands first), "
                                     "or leave ndvi out with --index ngrdi --index vari --index exg")
        crowns_gdf = load_crowns(idtrees_dir)
        if site:
            crowns_gdf = crowns_gdf[crowns_gdf["site"].isin([s.upper() for s in site])]
        names = sorted(crowns_gdf["rsFile"].unique())
        if max_images:
            names = names[:max_images]
        rgb_dir, hsi_dir = idtrees_dir / "RemoteSensing" / "RGB", idtrees_dir / "RemoteSensing" / "HSI"
        methods = [ThresholdMethod[m.upper()] for m in method]
        scales = [("literal", None)] + ([("drone", drone_gsd_cm / 100)] if drone_gsd_cm else [])
        logger.info(f"{len(crowns_gdf)} crowns in {len(names)} tiles | index {index} | watershed {method} | "
                    f"fusions {fusion} | scales {[s for s, _ in scales]}")

        rows = []
        t0 = time.time()
        for n_img, file_name in enumerate(names, start=1):
            path = rgb_dir / file_name
            if not path.exists():
                logger.warning(f"{path} not found; skipping")
                continue
            rgb, gsd, crowns = load_tile(path, crowns_gdf[crowns_gdf["rsFile"] == file_name], min_inside)
            if not crowns:
                continue
            valid = rgb.sum(axis=-1) > 0
            h, w = rgb.shape[:2]
            name, tile_site = path.stem, path.stem.split("_")[0]
            rgb_n = rgb_v23(rgb, valid)
            raw, v23 = {}, {}
            for idx in index:
                if idx == "ndvi":
                    try:
                        nir, red = read_red_nir(hsi_dir / f"{name}.tif", hsi_red_band, hsi_nir_band, (h, w))
                    except Exception as exc:
                        logger.warning(f"{name}: NDVI skipped ({exc})")
                        continue
                    raw["ndvi"] = v23["ndvi"] = ndvi_from(nir, red)
                else:
                    raw[idx] = compute_index(idx, rgb)
                    v23[idx] = index_v23(rgb, idx)

            def score(base, labels, veg, protos):
                for pname, lo, hi in protos:
                    lab = labels if lo is None else filter_by_area(labels, lo, hi).labels
                    lab = relabel_sequential(lab)[0].astype(np.int32)
                    for r in evaluate_crowns(lab, crowns, veg):
                        rows.append(base | {"protocol": pname} | r)

            for scale_name, drone_gsd in scales:
                s = drone_gsd / gsd if drone_gsd else 1.0
                protos = [("none", None, None)] + [
                    (p.name, max(1, int(round(p.min_area * s * s))), max(2, int(round(p.max_area * s * s))))
                    for p in DEFAULT_AREA_PROTOCOLS]
                apply_scale(s)
                min_distance = max(1, int(round(config.WATERSHED_MIN_DISTANCE * s)))
                min_object = max(1, int(round(config.NDVI_MASK_MIN_OBJECT_SIZE * s * s)))
                n_slic = int(np.clip(round(SLIC_N_SEGMENTS * (h * w / 1e6) / (s * s)), 1, max_segments))
                if n_img == 1:
                    logger.info(f"[{scale_name}] tile {w}x{h} px at {gsd * 100:.0f} cm: min_distance {min_distance} px "
                                f"({min_distance * gsd:.1f} m), min_object {min_object} px, SLIC n={n_slic}, "
                                f"protocols {protos[1:]}")
                for idx in raw:
                    base = {"image": name, "site": tile_site, "scale": scale_name, "index": idx}
                    for m in methods:
                        try:
                            res = segment_watershed(rgb, raw[idx], ndvi_method=m, min_distance=min_distance,
                                                    min_object_size=min_object)
                        except ValueError:
                            res = None
                        labels = np.zeros((h, w), np.int32) if res is None else np.where(valid, res.labels, 0)
                        veg = np.zeros((h, w), bool) if res is None else res.ndvi_mask & valid
                        score(base | {"algorithm": "watershed", "variant": m.value}, labels, veg, protos)
                    mask, _ = mask_v23(normalize_band(v23[idx], valid), valid, min_object)
                    if not mask.any():
                        for fname in fusion:
                            score(base | {"algorithm": "slic", "variant": fname}, np.zeros((h, w), np.int32), mask, protos)
                        continue
                    masked = rgb_n * mask[..., None]
                    labels = skimage_slic(masked, n_segments=n_slic, compactness=SLIC_COMPACTNESS, sigma=SLIC_SIGMA,
                                          mask=mask, start_label=1, channel_axis=-1)
                    for fname in fusion:
                        meth, params = FUSIONS_V23[fname]
                        fused = merge_segments(masked, labels, meth, params).labels
                        score(base | {"algorithm": "slic", "variant": fname}, fused, mask, protos)
            logger.info(f"[{n_img}/{len(names)}] {name}: {len(crowns)} crowns | {time.time() - t0:.0f} s")

        if not rows:
            logger.error("Nothing evaluated.")
            raise typer.Exit(1)
        out_dir.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "crowns.csv", index=False)
        by = ["scale", "index", "algorithm", "variant", "protocol"]
        agg = dict(crowns=("best_iou", "size"), recall_04=("matched_04", "mean"), recall_05=("matched_05", "mean"),
                   mean_iou=("best_iou", "mean"), mask_recall=("mask_recall", "mean"),
                   fragments=("n_fragments", "mean"), merged=("merged", "mean"))
        summary = pd.concat([df.groupby(["site", *by]).agg(**agg).reset_index(),
                             df.assign(site="ALL").groupby(["site", *by]).agg(**agg).reset_index()], ignore_index=True)
        summary.to_csv(out_dir / "summary.csv", index=False)
        pd.set_option("display.width", 250)
        table = summary[(summary["site"] == "ALL") & (summary["protocol"] == "none")]
        logger.info("\nALL tiles, no area filter (recall only: precision cannot be measured):\n"
                    + table.sort_values(["scale", "algorithm", "variant", "recall_05"], ascending=[True, True, True, False])
                    [["scale", "algorithm", "variant", "index", "crowns", "recall_05", "recall_04", "mean_iou",
                      "mask_recall", "fragments", "merged"]].round(3).to_string(index=False))
        logger.success(f"Saved crowns.csv and summary.csv in {out_dir}")

    return app


if __name__ == "__main__":
    _cli()()
