"""
Contact sheets of the IDTReeS / NEON tiles used by evaluate_idtrees, with the field-delineated
crowns drawn on top, so the tiles can be inspected and a subset chosen.

Each panel: RGB tile (20 m x 20 m, 10 cm/px) upsampled for display, field crowns in yellow,
title = tile name, site and number of crowns (crowns with >= 50% of their area inside the tile).

Outputs in data/interim/idtrees_contact/:
    sheet_XX.png   20 tiles per sheet, ordered by site and tile number
    tiles.csv      one row per tile: name, site, crowns, crown cover, no-data share

Usage:
    python -m tree_detection_cv.segmentation.idtrees_contact
    python -m tree_detection_cv.segmentation.idtrees_contact --site OSBS --per-sheet 12
    python -m tree_detection_cv.segmentation.idtrees_contact --png      (one large PNG per tile)
"""

from __future__ import annotations

from pathlib import Path
import re


def _tile_key(name: str) -> tuple[str, int]:
    match = re.match(r"([A-Za-z]+)_(\d+)", name)
    return (match.group(1), int(match.group(2))) if match else (name, 0)


def _cli():
    import matplotlib

    matplotlib.use("Agg")
    import geopandas as gpd
    from loguru import logger
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd
    import rasterio
    from rasterio.features import rasterize
    from skimage.segmentation import find_boundaries
    import typer

    from ..config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR

    app = typer.Typer()

    @app.command()
    def main(
        idtrees_dir: Path = typer.Option(EXTERNAL_DATA_DIR / "idtrees" / "train"),
        out_dir: Path = typer.Option(INTERIM_DATA_DIR / "idtrees_contact"),
        site: list[str] = typer.Option([], "--site", help="MLBS and/or OSBS. Empty = both."),
        per_sheet: int = typer.Option(20),
        min_inside: float = typer.Option(0.5),
        png: bool = typer.Option(False, "--png", help="Also save each tile as a large PNG (with and without crowns)."),
        scale: int = typer.Option(4, help="Upsampling factor of the --png images."),
    ) -> None:
        shapes = sorted((idtrees_dir / "ITC").glob("*.shp"))
        gdf = pd.concat([gpd.read_file(p) for p in shapes], ignore_index=True)
        link = pd.read_csv(idtrees_dir / "Field" / "itc_rsFile.csv")
        key = "indvdID" if "indvdID" in gdf.columns and "indvdID" in link.columns else "id"
        gdf = gpd.GeoDataFrame(gdf.merge(link[[key, "rsFile"]], on=key, how="inner"), crs=gdf.crs)

        rgb_dir = idtrees_dir / "RemoteSensing" / "RGB"
        names = sorted(gdf["rsFile"].unique(), key=lambda n: _tile_key(Path(n).stem))
        if site:
            names = [n for n in names if n.split("_")[0] in {s.upper() for s in site}]

        tiles, rows = [], []
        for file_name in names:
            path = rgb_dir / file_name
            if not path.exists():
                continue
            with rasterio.open(path) as src:
                rgb = np.moveaxis(src.read([1, 2, 3]), 0, -1)
                transform, crs, shape, gsd = src.transform, src.crs, (src.height, src.width), abs(src.res[0])
            crowns = gdf[gdf["rsFile"] == file_name]
            if crowns.crs is not None and crs is not None and crowns.crs != crs:
                crowns = crowns.to_crs(crs)
            labels = np.zeros(shape, dtype=np.int32)
            n = 0
            for geom in crowns.geometry:
                m = rasterize([(geom, 1)], out_shape=shape, transform=transform, dtype="uint8").astype(bool)
                full = geom.area / gsd**2
                if full > 0 and m.sum() / full >= min_inside:
                    n += 1
                    labels[m & (labels == 0)] = n
            stem = Path(file_name).stem
            nodata = float((rgb.sum(axis=-1) == 0).mean())
            rows.append({"tile": stem, "site": stem.split("_")[0], "crowns": n,
                         "crown_cover": float((labels > 0).mean()), "nodata": nodata})
            if png:
                from PIL import Image

                png_dir = out_dir / "tiles"
                png_dir.mkdir(parents=True, exist_ok=True)
                up = np.kron(rgb, np.ones((scale, scale, 1), dtype=rgb.dtype))
                Image.fromarray(up).save(png_dir / f"{stem}.png")
                drawn = up.copy()
                drawn[find_boundaries(np.kron(labels, np.ones((scale, scale), dtype=labels.dtype)))] = (255, 255, 0)
                Image.fromarray(drawn).save(png_dir / f"{stem}_copas.png")
            big = np.kron(rgb, np.ones((2, 2, 1), dtype=rgb.dtype))       # 2x for display
            edges = find_boundaries(np.kron(labels, np.ones((2, 2), dtype=labels.dtype)))
            big[edges] = (255, 255, 0)
            tiles.append((big, f"{stem}  ({n} copas)"))

        out_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(out_dir / "tiles.csv", index=False)
        cols = 5
        for start in range(0, len(tiles), per_sheet):
            chunk = tiles[start:start + per_sheet]
            rows_n = int(np.ceil(len(chunk) / cols))
            fig, axes = plt.subplots(rows_n, cols, figsize=(3.2 * cols, 3.4 * rows_n), squeeze=False)
            for ax in axes.flat:
                ax.axis("off")
            for ax, (img, title) in zip(axes.flat, chunk):
                ax.imshow(img)
                ax.set_title(title, fontsize=8)
            fig.tight_layout()
            path = out_dir / f"sheet_{start // per_sheet + 1:02d}.png"
            fig.savefig(path, dpi=100)
            plt.close(fig)
            logger.info(f"Saved {path}")
        logger.success(f"{len(tiles)} tiles; summary in {out_dir / 'tiles.csv'}")

    return app


if __name__ == "__main__":
    _cli()()