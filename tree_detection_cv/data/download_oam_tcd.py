"""
Downloads a small, filtered subset of OAM-TCD (Veitch-Michaelis et al., 2024) from the
HuggingFace Hub (restor/tcd) into data/external/oam_tcd/.

Only the requested images are fetched: the metadata columns are read first (no pixels),
images are selected by ecoregion/biome/split, and then only the parquet row groups that hold
the selected rows are read. The full dataset (~3.5 GB) is never downloaded.

Layout:
    data/external/oam_tcd/
        metadata.csv                  every image, no pixels (image_id, biome, lat/lon, split, ...)
        selection.csv                 chosen images (manifest for the experiments)
        images/{image_id}.tif         RGB GeoTIFF, 2048x2048, 10 cm/px
        masks/{image_id}.<ext>        semantic mask (tree cover)
        annotations/{image_id}.json   COCO instance annotations of that image

Notes:
    - `biome` follows Olson et al. (2001); 7 = tropical & subtropical grasslands, savannas and
      shrublands. `biome_name` holds the ecoregion name (e.g. "Cerrado").
    - Tiles from the same OAM survey (`oam_id`) come from the same flight and are strongly
      correlated, so `--max-per-survey` caps how many tiles one survey can contribute.
    - In the HF viewer the `lat`/`lon` columns look swapped (|lat| > 90). They are swapped back
      here when that is detected.
    - `stats` reads only the annotation text (no pixels) and computes per-tile structure:
      number of individual trees, tree cover, group ("canopy") cover, median crown area.
      `select` can then filter on it with criteria fixed before looking at any image.
      It also measures how homogeneous the stand is: coefficient of variation of crown area
      (low = same-size crowns) and the Clark-Evans ratio R of crown centres (R ~ 1 random,
      R > 1 regular spacing as in plantations, R < 1 clustered).
    - `landcover` reads ESA WorldCover 2021 (10 m, public COGs on AWS) around each candidate tile
      and stores the fraction of built-up, cropland, tree, grass... used to exclude urban and
      agricultural scenes. WorldCover is from 2021 and the OAM image may be from another year.

Usage:
    python -m tree_detection_cv.data.download_oam_tcd metadata
    python -m tree_detection_cv.data.download_oam_tcd biomes --biome 7
    python -m tree_detection_cv.data.download_oam_tcd stats --biome 7 --good 84 --good 339
    python -m tree_detection_cv.data.download_oam_tcd select --biome-name Cerrado --n 11 \
        --min-trees 20 --max-canopy-cover 0.5
    python -m tree_detection_cv.data.download_oam_tcd stats --all-biomes
    python -m tree_detection_cv.data.download_oam_tcd landcover --min-trees 20 --max-canopy-cover 0.5
    python -m tree_detection_cv.data.download_oam_tcd select --all-biomes --biome-name Cerrado --n 25 \
        --min-trees 20 --max-canopy-cover 0.5 --max-built 0.05 --max-cropland 0.3 \
        --max-clark-evans 1.4 --max-per-survey 1 --max-per-biome 4

    python -m tree_detection_cv.data.download_oam_tcd download
    python -m tree_detection_cv.data.download_oam_tcd download --split test
    python -m tree_detection_cv.data.download_oam_tcd contact

With the full dataset on disk (hf download restor/tcd --repo-type dataset --local-dir
data/external/oam_tcd/hf), every command reads the parquet files from there instead of the Hub.

Requires additionally rasterio for `landcover` and `contact` (pip install rasterio).
    python -m tree_detection_cv.data.download_oam_tcd download
    python -m tree_detection_cv.data.download_oam_tcd all --biome-name Cerrado --n 11

Requires: huggingface_hub, pyarrow (pip install huggingface_hub pyarrow)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
import typer

from ..config import EXTERNAL_DATA_DIR

app = typer.Typer()

HF_REPO = "datasets/restor/tcd"
OAM_DIR = EXTERNAL_DATA_DIR / "oam_tcd"

META_COLUMNS = [
    "image_id", "oam_id", "license", "biome", "biome_name", "lat", "lon",
    "validation_fold", "width", "height",
]
PIXEL_COLUMNS = ["image_id", "image", "annotation", "coco_annotations"]

SAVANNA_BIOME = 7  # Olson et al. (2001): tropical & subtropical grasslands, savannas & shrublands

# Category ids of the COCO annotations. In the HF viewer, id 1 covers large areas (groups of
# trees) and id 2 single crowns. VERIFY against the `categories` of the COCO files in the
# Zenodo test.tar.gz; `download` logs the median area per id as a sanity check.
CATEGORY_NAMES = {1: "canopy", 2: "tree"}
TREE_ID = next(k for k, v in CATEGORY_NAMES.items() if v == "tree")
CANOPY_ID = next(k for k, v in CATEGORY_NAMES.items() if v == "canopy")

GSD_M = 0.10  # OAM-TCD tiles are 10 cm/px


# ══════════════════════════════════════════════════════════════════════════════
# Hub access
# ══════════════════════════════════════════════════════════════════════════════


# The full dataset downloaded with `hf download restor/tcd --repo-type dataset --local-dir <dir>`
# is read from disk when present (default: data/external/oam_tcd/hf); otherwise from the Hub.
LOCAL_DIR: Path | None = None


def _filesystem():
    from huggingface_hub import HfFileSystem

    return HfFileSystem()


def _local_parquet_files() -> list[Path]:
    return sorted(LOCAL_DIR.rglob("*.parquet")) if LOCAL_DIR is not None else []


def _parquet_files(fs=None) -> list[str]:
    """Hub-style paths ('datasets/restor/tcd/data/...'), also used as keys in metadata.csv."""
    local = _local_parquet_files()
    if local:
        return [f"{HF_REPO}/{p.relative_to(LOCAL_DIR).as_posix()}" for p in local]
    files = sorted((fs or _filesystem()).glob(f"{HF_REPO}/**/*.parquet"))
    if not files:
        raise RuntimeError(f"No parquet files found in {HF_REPO}")
    return files


def _open(path: str):
    """Opens a parquet file by its Hub-style path, from LOCAL_DIR when available."""
    if LOCAL_DIR is not None:
        candidate = LOCAL_DIR / path.removeprefix(f"{HF_REPO}/")
        if not candidate.exists():  # different layout on disk: match by file name
            matches = [p for p in _local_parquet_files() if p.name == Path(path).name]
            candidate = matches[0] if matches else candidate
        if candidate.exists():
            return open(candidate, "rb")
        logger.warning(f"{path} not in {LOCAL_DIR}; reading it from the Hub")
    return _filesystem().open(path, "rb")


def _split_of(path: str) -> str:
    name = path.lower()
    if "test" in name:
        return "test"
    if "train" in name:
        return "train"
    return "unknown"


# ══════════════════════════════════════════════════════════════════════════════
# Metadata
# ══════════════════════════════════════════════════════════════════════════════


def _fix_lat_lon(meta: pd.DataFrame) -> pd.DataFrame:
    if {"lat", "lon"} <= set(meta.columns) and (meta["lat"].abs() > 90).any():
        logger.warning("Detected |lat| > 90: 'lat' and 'lon' are swapped in the source; swapping back.")
        meta = meta.rename(columns={"lat": "lon", "lon": "lat"})
    return meta


def build_metadata(fs) -> pd.DataFrame:
    """Reads only the metadata columns of every parquet file, plus where each row lives."""
    import pyarrow.parquet as pq

    frames = []
    for path in _parquet_files(fs):
        with _open(path) as f:
            pf = pq.ParquetFile(f)
            columns = [c for c in META_COLUMNS if c in pf.schema_arrow.names]
            df = pf.read(columns=columns).to_pandas()
            sizes = [pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)]
        df["row_group"] = np.repeat(np.arange(len(sizes)), sizes)
        df["row_in_group"] = np.concatenate([np.arange(n) for n in sizes])
        df["parquet_file"] = path
        df["split"] = _split_of(path)
        frames.append(df)
        logger.info(f"{path}: {len(df)} rows")
    return _fix_lat_lon(pd.concat(frames, ignore_index=True))


def load_metadata(out_dir: Path, refresh: bool = False) -> pd.DataFrame:
    path = out_dir / "metadata.csv"
    if path.exists() and not refresh:
        return pd.read_csv(path)
    meta = build_metadata(None if _local_parquet_files() else _filesystem())
    out_dir.mkdir(parents=True, exist_ok=True)
    meta.to_csv(path, index=False)
    logger.success(f"Saved {path} ({len(meta)} images)")
    return meta


# ══════════════════════════════════════════════════════════════════════════════
# Annotation statistics (text only, no pixels)
# ══════════════════════════════════════════════════════════════════════════════


def _annotation_area(ann: dict) -> float:
    """COCO `area`; crowd entries come with area 0, so their bbox area is used (overestimate)."""
    area = float(ann.get("area") or 0.0)
    if area <= 0 and ann.get("bbox"):
        area = float(ann["bbox"][2]) * float(ann["bbox"][3])
    return area


def annotation_stats(annotations: list[dict], width: int, height: int) -> dict:
    """
    Per-tile structure. Covers are sums of annotation areas over the tile area: overlapping
    annotations are counted twice, so treat them as approximate.
    """
    tile = float(width * height)
    trees = [a for a in annotations if a.get("category_id") == TREE_ID and not a.get("iscrowd", 0)]
    canopy = [a for a in annotations if a.get("category_id") == CANOPY_ID]
    tree_areas = [_annotation_area(a) for a in trees]

    # Homogeneity: crown-size variability and spatial regularity of crown centres
    crown_cv = np.nan
    if len(tree_areas) >= 3 and np.mean(tree_areas) > 0:
        crown_cv = float(np.std(tree_areas) / np.mean(tree_areas))
    clark_evans = np.nan
    centres = np.array([[a["bbox"][0] + a["bbox"][2] / 2, a["bbox"][1] + a["bbox"][3] / 2]
                        for a in trees if a.get("bbox")])
    if len(centres) >= 3:
        from scipy.spatial import cKDTree

        nn_dist, _ = cKDTree(centres).query(centres, k=2)
        expected = 0.5 / np.sqrt(len(centres) / tile)  # mean NN distance of a Poisson process
        clark_evans = float(nn_dist[:, 1].mean() / expected)  # no edge correction: slightly high

    return {
        "n_trees": len(trees),
        "n_canopy": len(canopy),
        "n_crowd": sum(1 for a in annotations if a.get("iscrowd", 0)),
        "tree_cover": sum(tree_areas) / tile,
        "canopy_cover": sum(_annotation_area(a) for a in canopy) / tile,
        "median_tree_area_m2": float(np.median(tree_areas)) * GSD_M**2 if tree_areas else np.nan,
        "crown_area_cv": crown_cv,
        "clark_evans_r": clark_evans,
    }


def collect_stats(meta: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Reads only `image_id` + `coco_annotations` of the row groups holding the rows of `meta`.
    Returns (per-tile stats, per-annotation category/area rows for the category sanity check).
    """
    import pyarrow.parquet as pq

    rows, cat_rows = [], []
    for path, group in meta.groupby("parquet_file"):
        with _open(path) as f:
            pf = pq.ParquetFile(f)
            for rg, sub in group.groupby("row_group"):
                table = pf.read_row_group(int(rg), columns=["image_id", "coco_annotations"])
                lookup = dict(zip(table.column("image_id").to_pylist(),
                                  table.column("coco_annotations").to_pylist()))
                for row in sub.itertuples(index=False):
                    anns = _parse_coco(lookup[int(row.image_id)])
                    rows.append({"image_id": int(row.image_id),
                                 **annotation_stats(anns, int(row.width), int(row.height))})
                    cat_rows.extend({"category_id": a.get("category_id"),
                                     "iscrowd": a.get("iscrowd", 0),
                                     "area": a.get("area", np.nan)} for a in anns)
        logger.info(f"{path}: {len(group)} tiles")
    return pd.DataFrame(rows), pd.DataFrame(cat_rows)


def load_stats(out_dir: Path) -> pd.DataFrame | None:
    """stats.csv, joined with landcover.csv when it exists."""
    path = out_dir / "stats.csv"
    if not path.exists():
        return None
    stats = pd.read_csv(path)
    landcover_path = out_dir / "landcover.csv"
    if landcover_path.exists():
        stats = stats.merge(pd.read_csv(landcover_path), on="image_id", how="left")
    return stats


@dataclass
class Criteria:
    """Inclusion criteria; None disables a criterion. Fix them before looking at any image."""

    min_trees: int | None = None
    min_tree_cover: float | None = None
    max_tree_cover: float | None = None
    max_canopy_cover: float | None = None
    max_clark_evans: float | None = None   # excludes regularly spaced stands (plantations)
    min_crown_cv: float | None = None      # excludes same-size crowns (plantations)
    max_built: float | None = None         # WorldCover built-up fraction (urban)
    max_cropland: float | None = None      # WorldCover cropland fraction (agriculture)

    def active(self) -> dict:
        return {k: v for k, v in asdict(self).items() if v is not None}


# criterion -> (column, comparison)
_RULES = {
    "min_trees": ("n_trees", "ge"),
    "min_tree_cover": ("tree_cover", "ge"),
    "max_tree_cover": ("tree_cover", "le"),
    "max_canopy_cover": ("canopy_cover", "le"),
    "max_clark_evans": ("clark_evans_r", "le"),
    "min_crown_cv": ("crown_area_cv", "ge"),
    "max_built": ("lc_built", "le"),
    "max_cropland": ("lc_cropland", "le"),
}


def apply_criteria(pool: pd.DataFrame, stats: pd.DataFrame | None, criteria: Criteria | None) -> pd.DataFrame:
    """
    Keeps tiles meeting every active criterion. A tile missing the value a criterion needs
    (no stats, no land cover, too few crowns for the homogeneity measures) is dropped.
    """
    active = criteria.active() if criteria is not None else {}
    if not active:
        return pool
    if stats is None:
        raise typer.BadParameter("Selection criteria need stats.csv; run the `stats` command first.")

    merged = pool.merge(stats, on="image_id", how="inner")
    keep = np.ones(len(merged), dtype=bool)
    for name, value in active.items():
        column, op = _RULES[name]
        if column not in merged.columns:
            needs = "landcover" if column.startswith("lc_") else "stats (re-run it)"
            raise typer.BadParameter(f"--{name.replace('_', '-')} needs column '{column}'; run `{needs}` first.")
        values = merged[column]
        passed = (values >= value) if op == "ge" else (values <= value)
        passed &= values.notna()
        logger.info(f"  {name}={value}: {int(passed.sum())}/{len(merged)} pass on its own")
        keep &= passed.to_numpy()
    logger.info(f"Criteria {active}: {int(keep.sum())}/{len(pool)} tiles pass all")
    return merged[keep]


# ══════════════════════════════════════════════════════════════════════════════
# Land cover (ESA WorldCover 2021)
# ══════════════════════════════════════════════════════════════════════════════

WORLDCOVER_URL = (
    "https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
    "ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
)
WORLDCOVER_CLASSES = {
    10: "tree", 20: "shrub", 30: "grass", 40: "cropland", 50: "built", 60: "bare",
    70: "snow", 80: "water", 90: "wetland", 95: "mangrove", 100: "moss",
}


def worldcover_tile(lat: float, lon: float) -> str:
    """Name of the 3x3 degree WorldCover tile containing (lat, lon), from its south-west corner."""
    lat0 = int(np.floor(lat / 3) * 3)
    lon0 = int(np.floor(lon / 3) * 3)
    return f"{'N' if lat0 >= 0 else 'S'}{abs(lat0):02d}{'E' if lon0 >= 0 else 'W'}{abs(lon0):03d}"


def worldcover_path(tile: str) -> str:
    return "/vsicurl/" + WORLDCOVER_URL.format(tile=tile)


def landcover_fractions(points: pd.DataFrame, half_size_m: float) -> pd.DataFrame:
    """
    Fraction of each WorldCover class in a square of side 2*half_size_m centred on (lat, lon).
    The square is larger than an OAM tile (~205 m), so it also covers the case where the tile
    coordinate is a corner rather than the centre, and adds a little context around the tile.
    """
    import rasterio
    from rasterio.windows import from_bounds

    rows = []
    points = points.assign(_tile=[worldcover_tile(a, b) for a, b in zip(points["lat"], points["lon"])])
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        for tile, group in points.groupby("_tile"):
            try:
                src = rasterio.open(worldcover_path(tile))
            except Exception as exc:  # missing tile (e.g. open ocean) or network error
                logger.warning(f"WorldCover tile {tile} unavailable ({exc}); {len(group)} tile(s) skipped")
                continue
            with src:
                for row in group.itertuples(index=False):
                    dlat = half_size_m / 111_320
                    dlon = half_size_m / (111_320 * max(np.cos(np.radians(row.lat)), 1e-6))
                    window = from_bounds(row.lon - dlon, row.lat - dlat, row.lon + dlon, row.lat + dlat,
                                         src.transform)
                    data = src.read(1, window=window, boundless=True, fill_value=0)
                    valid = data[data > 0]
                    out = {"image_id": int(row.image_id)}
                    for code, name in WORLDCOVER_CLASSES.items():
                        out[f"lc_{name}"] = float((valid == code).mean()) if valid.size else np.nan
                    rows.append(out)
            logger.info(f"WorldCover {tile}: {len(group)} tile(s)")
    return pd.DataFrame(rows)


# ══════════════════════════════════════════════════════════════════════════════
# Selection
# ══════════════════════════════════════════════════════════════════════════════


def select_images(
    meta: pd.DataFrame,
    biome_names: list[str],
    biomes: list[int],
    split: str,
    n: int,
    max_per_survey: int,
    seed: int,
    image_ids: list[int],
    stats: pd.DataFrame | None = None,
    criteria: Criteria | None = None,
    max_per_biome: int | None = None,
) -> pd.DataFrame:
    """
    Explicit `image_ids` win. Otherwise: tiles meeting the structural criteria (if any), with
    ecoregion in `biome_names` first, then filled with tiles from `biomes`. At most
    `max_per_survey` tiles per OAM survey (the cap is applied after the criteria).
    """
    if image_ids:
        chosen = meta[meta["image_id"].isin(image_ids)].assign(selected_by="image_id")
        missing = set(image_ids) - set(chosen["image_id"])
        if missing:
            logger.warning(f"image_ids not found: {sorted(missing)}")
        return chosen.sort_values("image_id")

    pool = meta if split == "all" else meta[meta["split"] == split]
    pool = apply_criteria(pool, stats, criteria)
    names = {b.casefold() for b in biome_names}
    # Shuffle once, put the preferred ecoregions first, then cap per survey and per biome, so
    # the caps keep preferred tiles before the others (deterministic, spreads tiles across flights)
    pool = pool.sample(frac=1.0, random_state=seed)
    preferred = pool["biome_name"].astype(str).str.casefold().isin(names)
    pool = pd.concat([pool[preferred], pool[~preferred]])
    pool = pool.groupby("oam_id", sort=False).head(max_per_survey)
    if max_per_biome is not None:
        pool = pool.groupby("biome", sort=False).head(max_per_biome)

    by_name = pool[pool["biome_name"].astype(str).str.casefold().isin(names)]
    chosen = by_name.head(n).assign(selected_by="biome_name")

    if len(chosen) < n and biomes:
        rest = pool[pool["biome"].isin(biomes) & ~pool["image_id"].isin(chosen["image_id"])]
        chosen = pd.concat([chosen, rest.head(n - len(chosen)).assign(selected_by="biome")])

    # Order of the draw: inspect the tiles in this order and keep the first ones that pass
    chosen = chosen.assign(draw_order=np.arange(1, len(chosen) + 1))
    if len(chosen) < n:
        logger.warning(f"Only {len(chosen)} images match the filters (asked for {n}).")
    if names and by_name.empty:
        logger.warning(f"No ecoregion named {biome_names}; run the `biomes` command to see the names.")
    return chosen.sort_values("draw_order")


# ══════════════════════════════════════════════════════════════════════════════
# Download
# ══════════════════════════════════════════════════════════════════════════════


def _image_bytes(cell) -> bytes:
    """HF Image cells are {'bytes': ..., 'path': ...}."""
    data = cell.get("bytes") if isinstance(cell, dict) else cell
    if not data:
        raise ValueError("Empty image cell")
    return data


def _extension(data: bytes) -> str:
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return ".tif"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return ".png"
    if data[:2] == b"\xff\xd8":
        return ".jpg"
    return ".bin"


def _parse_coco(raw) -> list[dict]:
    """`coco_annotations` is a JSON string, sometimes double-encoded."""
    value = raw
    while isinstance(value, (str, bytes)):
        value = json.loads(value)
    return value or []


def _done(out_dir: Path, image_id: int) -> bool:
    return (
        any((out_dir / "images").glob(f"{image_id}.*"))
        and any((out_dir / "masks").glob(f"{image_id}.*"))
        and (out_dir / "annotations" / f"{image_id}.json").exists()
    )


def _write_record(record: dict, meta_row, out_dir: Path) -> list[dict]:
    image_id = int(record["image_id"])
    for folder, column in (("images", "image"), ("masks", "annotation")):
        data = _image_bytes(record[column])
        target = out_dir / folder / f"{image_id}{_extension(data)}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)

    annotations = _parse_coco(record["coco_annotations"])
    image_file = next((out_dir / "images").glob(f"{image_id}.*")).name
    coco = {
        "images": [{
            "id": image_id,
            "file_name": image_file,
            "width": int(getattr(meta_row, "width", 2048)),
            "height": int(getattr(meta_row, "height", 2048)),
        }],
        "annotations": annotations,
        "categories": [{"id": k, "name": v} for k, v in CATEGORY_NAMES.items()],
    }
    target = out_dir / "annotations" / f"{image_id}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(coco))
    return annotations


def download_selection(selection: pd.DataFrame, out_dir: Path) -> None:
    """Reads only the row groups that hold the selected rows."""
    import pyarrow.parquet as pq

    todo = selection[[not _done(out_dir, int(i)) for i in selection["image_id"]]]
    if todo.empty:
        logger.info("Every selected image is already on disk.")
        return

    stats = []
    for path, group in todo.groupby("parquet_file"):
        with _open(path) as f:
            pf = pq.ParquetFile(f)
            columns = [c for c in PIXEL_COLUMNS if c in pf.schema_arrow.names]
            for rg, rows in group.groupby("row_group"):
                table = pf.read_row_group(int(rg), columns=columns)
                for row in rows.itertuples(index=False):
                    record = table.slice(int(row.row_in_group), 1).to_pylist()[0]
                    if int(record["image_id"]) != int(row.image_id):
                        raise RuntimeError(
                            f"Row mismatch in {path} rg={rg}: expected {row.image_id}, "
                            f"got {record['image_id']}. Rebuild metadata with --refresh."
                        )
                    for ann in _write_record(record, row, out_dir):
                        stats.append({"category_id": ann.get("category_id"),
                                      "iscrowd": ann.get("iscrowd", 0),
                                      "area": ann.get("area", np.nan)})
                    logger.info(f"image {row.image_id} saved")

    if stats:
        df = pd.DataFrame(stats)
        summary = df.groupby(["category_id", "iscrowd"])["area"].agg(["count", "median"])
        logger.info(f"\nAnnotations per category (check CATEGORY_NAMES = {CATEGORY_NAMES}):\n"
                    f"{summary.round(1).to_string()}")
    logger.success(f"Downloaded {len(todo)} image(s) to {out_dir}")


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

OutDir = typer.Option(OAM_DIR, help="Destination directory.")


@app.command()
def metadata(out_dir: Path = OutDir, refresh: bool = typer.Option(False)) -> None:
    """Reads metadata only (no pixels) and saves metadata.csv."""
    meta = load_metadata(out_dir, refresh)
    logger.info(f"\nImages per biome and split:\n"
                f"{meta.pivot_table(index='biome', columns='split', values='image_id', aggfunc='count', fill_value=0)}")


@app.command()
def biomes(
    out_dir: Path = OutDir,
    biome: int = typer.Option(SAVANNA_BIOME, help="Olson biome id."),
) -> None:
    """Lists the ecoregions (biome_name) of one biome, with tile and survey counts."""
    meta = load_metadata(out_dir)
    sub = meta[meta["biome"] == biome]
    table = sub.groupby("biome_name").agg(tiles=("image_id", "count"), surveys=("oam_id", "nunique"))
    logger.info(f"\nEcoregions in biome {biome}:\n{table.sort_values('tiles', ascending=False).to_string()}")


STAT_COLUMNS = ["n_trees", "n_canopy", "tree_cover", "canopy_cover", "median_tree_area_m2",
                "crown_area_cv", "clark_evans_r"]
LANDCOVER_COLUMNS = ["lc_built", "lc_cropland", "lc_tree", "lc_shrub", "lc_grass", "lc_bare"]


@app.command()
def stats(
    out_dir: Path = OutDir,
    biome: list[int] = typer.Option([SAVANNA_BIOME], "--biome", help="Olson biome ids (repeatable)."),
    all_biomes: bool = typer.Option(False, "--all-biomes", help="Every tile of the dataset (ignores --biome)."),
    good: list[int] = typer.Option([], "--good", help="Tiles judged usable by eye (repeatable)."),
) -> None:
    """
    Per-tile structure from the annotations only (no pixels) -> stats.csv. With --good, compares
    the tiles judged usable against the other inspected tiles of selection.csv.
    """
    meta = load_metadata(out_dir)
    sub = meta if all_biomes else meta[meta["biome"].isin(biome)]
    tile_stats, cat_stats = collect_stats(sub)
    tile_stats.to_csv(out_dir / "stats.csv", index=False)
    logger.success(f"Saved {out_dir / 'stats.csv'} ({len(tile_stats)} tiles)")

    if not cat_stats.empty:
        summary = cat_stats.groupby(["category_id", "iscrowd"])["area"].agg(["count", "median"])
        logger.info(f"\nCategory check (expect canopy = larger areas; CATEGORY_NAMES = {CATEGORY_NAMES}):\n"
                    f"{summary.round(1).to_string()}")

    table = sub[["image_id", "oam_id", "biome", "biome_name"]].merge(tile_stats, on="image_id")
    group = "biome" if all_biomes else "biome_name"
    summary = table.groupby(group).agg(tiles=("image_id", "count"), surveys=("oam_id", "nunique"),
                                       **{c: (c, "median") for c in STAT_COLUMNS})
    logger.info(f"\nPer {group} (stats are medians over tiles):\n{summary.round(3).to_string()}")

    if good:
        selection_path = out_dir / "selection.csv"
        inspected = set(pd.read_csv(selection_path)["image_id"]) if selection_path.exists() else set()
        table["judgement"] = np.where(table["image_id"].isin(good), "good",
                                      np.where(table["image_id"].isin(inspected), "rejected", "unseen"))
        seen = table[table["judgement"] != "unseen"].sort_values(["judgement", "image_id"])
        logger.info("\nInspected tiles:\n"
                    + seen[["image_id", "oam_id", "judgement", *STAT_COLUMNS]].round(3).to_string(index=False))


def _select(out_dir, biome_name, biome, split, n, max_per_survey, seed, image_id,
            criteria: Criteria | None = None, all_biomes=False, max_per_biome=None) -> pd.DataFrame:
    meta = load_metadata(out_dir)
    if all_biomes:
        # No ecoregion preference unless --biome-name is given explicitly
        biome = sorted(meta["biome"].dropna().astype(int).unique())
    elif not biome_name:
        biome_name = ["Cerrado"]
    selection = select_images(
        meta, biome_name, biome, split, n, max_per_survey, seed, image_id,
        stats=load_stats(out_dir), criteria=criteria, max_per_biome=max_per_biome,
    )
    selection.to_csv(out_dir / "selection.csv", index=False)
    cols = ["draw_order", "image_id", "biome", "biome_name", "lat", "lon", "selected_by", *STAT_COLUMNS,
            *LANDCOVER_COLUMNS]
    if not selection.empty:
        logger.info(f"\n{len(selection)} tiles, {selection['oam_id'].nunique()} surveys, "
                    f"{selection['biome'].nunique()} biomes")
    logger.info(f"\n{selection[[c for c in cols if c in selection.columns]].round(3).to_string(index=False)}")
    logger.success(f"Saved {out_dir / 'selection.csv'}")
    return selection


@app.command()
def select(
    out_dir: Path = OutDir,
    biome_name: list[str] = typer.Option([], "--biome-name",
                                         help="Preferred ecoregion (repeatable). Default: Cerrado, or none with --all-biomes."),
    biome: list[int] = typer.Option([SAVANNA_BIOME], "--biome", help="Fallback Olson biome ids (repeatable)."),
    split: str = typer.Option("all", help="train, test or all."),
    n: int = typer.Option(11),
    max_per_survey: int = typer.Option(2, help="Max tiles per OAM survey (same flight)."),
    seed: int = typer.Option(0),
    image_id: list[int] = typer.Option([], "--image-id", help="Explicit image ids; overrides filters."),
    min_trees: int | None = typer.Option(None, help="Min. individual trees annotated (needs stats.csv)."),
    min_tree_cover: float | None = typer.Option(None, help="Min. fraction of the tile covered by trees."),
    max_tree_cover: float | None = typer.Option(None, help="Max. fraction of the tile covered by trees."),
    max_canopy_cover: float | None = typer.Option(None, help="Max. fraction covered by tree groups (canopy)."),
    max_clark_evans: float | None = typer.Option(None, help="Max. Clark-Evans R of crown centres (regular spacing)."),
    min_crown_cv: float | None = typer.Option(None, help="Min. coefficient of variation of crown area."),
    max_built: float | None = typer.Option(None, help="Max. WorldCover built-up fraction (needs landcover)."),
    max_cropland: float | None = typer.Option(None, help="Max. WorldCover cropland fraction (needs landcover)."),
    all_biomes: bool = typer.Option(False, "--all-biomes", help="Draw from every biome (ignores --biome)."),
    max_per_biome: int | None = typer.Option(None, help="Max. tiles per Olson biome, for diversity."),
) -> None:
    """Chooses the images and saves selection.csv (does not download pixels)."""
    criteria = Criteria(min_trees, min_tree_cover, max_tree_cover, max_canopy_cover,
                        max_clark_evans, min_crown_cv, max_built, max_cropland)
    _select(out_dir, biome_name, biome, split, n, max_per_survey, seed, image_id,
            criteria, all_biomes, max_per_biome)


@app.command()
def landcover(
    out_dir: Path = OutDir,
    min_trees: int | None = typer.Option(20, help="Only tiles with at least this many trees (limits queries)."),
    max_canopy_cover: float | None = typer.Option(0.5, help="Only tiles with at most this group cover."),
    half_size_m: float = typer.Option(250.0, help="Half side of the square read around each tile, in m."),
    refresh: bool = typer.Option(False, help="Recompute tiles already in landcover.csv."),
) -> None:
    """
    ESA WorldCover 2021 class fractions around each candidate tile -> landcover.csv.
    Only tiles passing --min-trees/--max-canopy-cover are queried, to keep the number of reads low.
    """
    meta = load_metadata(out_dir)
    stats_path = out_dir / "stats.csv"
    if not stats_path.exists():
        raise typer.BadParameter("stats.csv not found; run `stats --all-biomes` first.")
    pool = apply_criteria(meta, pd.read_csv(stats_path),
                          Criteria(min_trees=min_trees, max_canopy_cover=max_canopy_cover))

    path = out_dir / "landcover.csv"
    existing = pd.read_csv(path) if path.exists() and not refresh else pd.DataFrame(columns=["image_id"])
    todo = pool[~pool["image_id"].isin(existing["image_id"])]
    logger.info(f"{len(todo)} tile(s) to query ({len(existing)} already in {path.name})")
    if not todo.empty:
        new = landcover_fractions(todo[["image_id", "lat", "lon"]], half_size_m)
        existing = pd.concat([existing, new], ignore_index=True) if len(existing) else new
        existing.to_csv(path, index=False)
        logger.success(f"Saved {path} ({len(existing)} tiles)")

    table = pool.merge(existing, on="image_id")
    if not table.empty:
        share = {f"built > {t:.0%}": float((table['lc_built'] > t).mean()) for t in (0.01, 0.05, 0.10)}
        share |= {f"cropland > {t:.0%}": float((table['lc_cropland'] > t).mean()) for t in (0.1, 0.3, 0.5)}
        logger.info("\nShare of candidate tiles above each level:\n"
                    + pd.Series(share).round(3).to_string())


SPLITS = ("train", "test", "all")


@app.command()
def download(
    out_dir: Path = OutDir,
    split: str | None = typer.Option(
        None,
        help="train, test or all: downloads every image of the split, listed in "
        "selection_split_<split>.csv (selection.csv is left untouched). Without it, downloads "
        "the images of selection.csv.",
    ),
) -> None:
    """Downloads the images listed in selection.csv, or every image of a split."""
    if split is None:
        path = out_dir / "selection.csv"
        if not path.exists():
            raise typer.BadParameter(f"{path} not found; run `select` first or pass --split.")
        download_selection(pd.read_csv(path), out_dir)
        return
    if split not in SPLITS:
        raise typer.BadParameter(f"--split must be one of {SPLITS}, got {split!r}")
    meta = load_metadata(out_dir)
    selection = meta if split == "all" else meta[meta["split"] == split]
    selection.to_csv(out_dir / f"selection_split_{split}.csv", index=False)
    logger.info(f"{len(selection)} image(s) in the {split} split")
    download_selection(selection, out_dir)


@app.command("all")
def run_all(
    out_dir: Path = OutDir,
    biome_name: list[str] = typer.Option([], "--biome-name"),
    biome: list[int] = typer.Option([SAVANNA_BIOME], "--biome"),
    split: str = typer.Option("all"),
    n: int = typer.Option(11),
    max_per_survey: int = typer.Option(2),
    seed: int = typer.Option(0),
    image_id: list[int] = typer.Option([], "--image-id"),
) -> None:
    """metadata + select + download (without structural/land-cover criteria; use `select` for those)."""
    selection = _select(out_dir, biome_name, biome, split, n, max_per_survey, seed, image_id)
    download_selection(selection, out_dir)


def image_quality(rgb: np.ndarray) -> dict:
    """
    No-data share (R = G = B = 0) and sharpness = variance of the Laplacian of the grayscale on
    valid pixels (Pech-Pacheco et al., 2000). Higher = sharper. It also grows with scene texture,
    so compare it between similar scenes and use it as an aid to the visual check, not a rule.
    """
    valid = rgb.sum(axis=-1) > 0
    gray = rgb.astype(np.float32).mean(axis=-1)
    lap = ndi.laplace(gray)
    inner = ndi.binary_erosion(valid, iterations=2)  # avoid the edge of the no-data area
    return {
        "nodata": float(1 - valid.mean()),
        "sharpness": float(lap[inner].var()) if inner.any() else float("nan"),
    }


@app.command()
def contact(
    out_dir: Path = OutDir,
    per_sheet: int = typer.Option(12, help="Tiles per sheet."),
    thumb_px: int = typer.Option(512, help="Thumbnail side, in px."),
) -> None:
    """
    Contact sheets of the downloaded tiles of selection.csv, in draw order, labelled with
    draw order, image_id, ecoregion, number of trees and share of no-data (black) pixels.
    Inspect them against exclusion rules written beforehand and keep the first tiles that pass.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import rasterio
    from rasterio.enums import Resampling

    selection = pd.read_csv(out_dir / "selection.csv")
    if "draw_order" not in selection.columns:
        selection = selection.assign(draw_order=np.arange(1, len(selection) + 1))
    selection = selection.sort_values("draw_order")
    sheet_dir = out_dir / "contact_sheets"
    sheet_dir.mkdir(parents=True, exist_ok=True)

    tiles, quality = [], []
    for row in selection.itertuples(index=False):
        files = sorted((out_dir / "images").glob(f"{int(row.image_id)}.*"))
        if not files:
            logger.warning(f"image {row.image_id} not downloaded; run `download` first")
            continue
        with rasterio.open(files[0]) as src:
            full = np.moveaxis(src.read([1, 2, 3]), 0, -1)
            thumb = src.read([1, 2, 3], out_shape=(3, thumb_px, thumb_px), resampling=Resampling.average)
        q = image_quality(full)
        quality.append({"image_id": int(row.image_id), "draw_order": int(row.draw_order), **q})
        rgb = np.moveaxis(thumb, 0, -1)
        label = (f"#{int(row.draw_order)}  id {int(row.image_id)}\n{str(row.biome_name)[:34]}\n"
                 f"{int(getattr(row, 'n_trees', 0) or 0)} árvores, sem dado {q['nodata']:.0%}, "
                 f"nitidez {q['sharpness']:.0f}")
        tiles.append((rgb, label))
    if quality:
        pd.DataFrame(quality).to_csv(out_dir / "quality.csv", index=False)
        logger.info(f"Saved {out_dir / 'quality.csv'} (sharpness = variance of the Laplacian, valid pixels)")

    cols = 4
    for start in range(0, len(tiles), per_sheet):
        chunk = tiles[start:start + per_sheet]
        rows_n = int(np.ceil(len(chunk) / cols))
        fig, axes = plt.subplots(rows_n, cols, figsize=(4 * cols, 4.4 * rows_n), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, (rgb, label) in zip(axes.flat, chunk):
            ax.imshow(rgb)
            ax.set_title(label, fontsize=8)
        fig.tight_layout()
        path = sheet_dir / f"sheet_{start // per_sheet + 1:02d}.png"
        fig.savefig(path, dpi=90)
        plt.close(fig)
        logger.info(f"Saved {path}")
    logger.success(f"{len(tiles)} tiles in {sheet_dir}")


@app.callback()
def _source(
    local_dir: Path = typer.Option(
        OAM_DIR / "hf", "--local-dir",
        help="Folder with the full dataset (hf download restor/tcd ...). Used when it exists.",
    ),
) -> None:
    global LOCAL_DIR
    LOCAL_DIR = local_dir if local_dir.exists() and any(local_dir.rglob("*.parquet")) else None
    logger.info(f"Reading OAM-TCD from {LOCAL_DIR if LOCAL_DIR else 'the HuggingFace Hub'}")


if __name__ == "__main__":
    app()