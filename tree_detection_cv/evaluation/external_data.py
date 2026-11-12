"""
Loaders of the external datasets.

    NEON      field-delineated crowns (`crown_polygons` of the NeonTreeEvaluation R package) over
              the `{plot}_competition.tif` RGB plots. The bounding boxes are not used.
    OAM-TCD   tree instances are the crowns, canopy regions the ignore mask. The images are one
              of the samples of `OamSample`: groups.csv, the official test split, or the train
              split without the images of the parameter searches

Converting the crowns needs `rdata`, which is not a project dependency:

    uv run --no-sync --with rdata python -m tree_detection_cv.evaluation.external_data
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
from urllib.request import urlretrieve

from affine import Affine
from loguru import logger
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
import typer

from ..config import EXTERNAL_DATA_DIR, NEON_CROWNS_DIR, NEON_CROWNS_URL, PROJ_ROOT
from ..types.eval_image import EvalImage
from ..types.external_dataset import ExternalDataset
from ..types.ground_truth import GroundTruth, GTCrown
from ..types.oam_sample import OamSample

NEON_RGB_DIR = EXTERNAL_DATA_DIR / "neontree" / "evaluation" / "evaluation" / "RGB"
NEON_CROWNS_RDA = NEON_CROWNS_DIR / "crown_polygons.rda"
NEON_CROWNS_JSON = NEON_CROWNS_DIR / "crown_polygons.json"
OAM_DIR = EXTERNAL_DATA_DIR / "oam_tcd"
OAM_GROUPS = PROJ_ROOT / "groups.csv"
OAM_METADATA = OAM_DIR / "metadata.csv"
OAM_SEARCH_LIST = OAM_DIR / "selection_mask_search.csv"  # images of the parameter searches
OAM_UNKNOWN_GROUP = "desconhecido"

OAM_TREE = "tree"
OAM_CANOPY = "canopy"


def _read_rgb(path: Path) -> tuple[np.ndarray, Affine]:
    with rasterio.open(path) as src:
        return src.read([1, 2, 3]).transpose(1, 2, 0).astype(np.uint8, copy=False), src.transform


def _rasterize_rings(
    rings: list, shape: tuple[int, int], transform: Affine = Affine.identity()
) -> np.ndarray:
    """Union of the rings: multi-part crowns are separate rings in both datasets' files."""
    polygons = [{"type": "Polygon", "coordinates": [ring]} for ring in rings if len(ring) >= 3]
    if not polygons:
        return np.zeros(shape, dtype=bool)
    return rasterize(
        [(polygon, 1) for polygon in polygons], out_shape=shape, transform=transform, dtype="uint8"
    ).astype(bool)


def _crop_crown(mask: np.ndarray) -> GTCrown | None:
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        return None
    r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    return GTCrown(bbox=(int(r0), int(c0), int(r1), int(c1)), mask=mask[r0:r1, c0:c1], is_box=False)


# NEON


def _neon_crowns_by_plot() -> dict[str, list[dict]]:
    if not NEON_CROWNS_JSON.exists():
        raise FileNotFoundError(f"{NEON_CROWNS_JSON} not found; run this module first.")
    by_plot = defaultdict(list)
    for crown in json.loads(NEON_CROWNS_JSON.read_text()):
        by_plot[crown["plotID"]].append(crown)
    return dict(by_plot)


def neon_rgb_path(plot: str) -> Path:
    return NEON_RGB_DIR / f"{plot}_competition.tif"


def neon_items() -> tuple[list[tuple[str, str]], list[str]]:
    """((plot, site) of the plots with imagery, plots without imagery on disk)."""
    by_plot = _neon_crowns_by_plot()
    items = [(p, crowns[0]["siteID"]) for p, crowns in sorted(by_plot.items())
             if neon_rgb_path(p).exists()]
    return items, sorted(p for p in by_plot if not neon_rgb_path(p).exists())


def load_neon(plot: str, site: str) -> EvalImage:
    rgb, transform = _read_rgb(neon_rgb_path(plot))
    shape = rgb.shape[:2]
    masks = [_rasterize_rings(c["rings"], shape, transform) for c in _neon_crowns_by_plot()[plot]]
    crowns = [crown for crown in map(_crop_crown, masks) if crown is not None]
    return EvalImage(
        dataset=ExternalDataset.NEON,
        image_id=plot,
        group=site,
        rgb=rgb,
        gt=GroundTruth(crowns=crowns, image_shape=shape, exhaustive=False),
        n_references_outside=len(masks) - len(crowns),
    )


# OAM-TCD


def decode_uncompressed_rle(segmentation: dict) -> np.ndarray:
    """COCO uncompressed RLE: alternating background/foreground runs, column-major."""
    height, width = segmentation["size"]
    counts = np.asarray(segmentation["counts"], dtype=np.int64)
    values = np.arange(counts.size) % 2 == 1
    return np.repeat(values, counts).reshape((height, width), order="F")


def _oam_annotation_mask(annotation: dict, shape: tuple[int, int]) -> np.ndarray:
    segmentation = annotation["segmentation"]
    if isinstance(segmentation, dict):
        return decode_uncompressed_rle(segmentation)
    rings = [np.asarray(s, dtype=float).reshape(-1, 2).tolist() for s in segmentation]
    return _rasterize_rings(rings, shape)


def oam_sample_table(sample: OamSample = OamSample.GROUPS) -> pd.DataFrame:
    """
    (image_id, group) of every image of `sample`, on disk or not. The group is the one of
    groups.csv, or the ecoregion (`biome_name`) for the splits.
    """
    if sample is OamSample.GROUPS:
        table = pd.read_csv(OAM_GROUPS)[["image_id", "group"]]
    else:
        meta = pd.read_csv(OAM_METADATA)
        table = meta[meta["split"] == sample.value]
        if sample is OamSample.TRAIN and OAM_SEARCH_LIST.exists():
            table = table[~table["image_id"].isin(pd.read_csv(OAM_SEARCH_LIST)["image_id"])]
        table = table.assign(group=table["biome_name"].fillna(OAM_UNKNOWN_GROUP))
    table = table[["image_id", "group"]].astype({"image_id": str, "group": str})
    return table.sort_values("image_id", key=lambda s: s.astype(int)).reset_index(drop=True)


def _oam_on_disk(image_id: str) -> bool:
    return (OAM_DIR / "images" / f"{image_id}.tif").exists() and (
        OAM_DIR / "annotations" / f"{image_id}.json"
    ).exists()


def oam_items(sample: OamSample = OamSample.GROUPS) -> tuple[list[tuple[str, str]], list[str]]:
    """((image_id, group) of the images of `sample` on disk, image ids missing on disk)."""
    table = oam_sample_table(sample)
    on_disk = table["image_id"].map(_oam_on_disk)
    items = list(zip(table.loc[on_disk, "image_id"], table.loc[on_disk, "group"]))
    return items, table.loc[~on_disk, "image_id"].tolist()


def load_oam_tcd(image_id: str, group: str) -> EvalImage:
    rgb, _ = _read_rgb(OAM_DIR / "images" / f"{image_id}.tif")
    shape = rgb.shape[:2]
    data = json.loads((OAM_DIR / "annotations" / f"{image_id}.json").read_text())
    names = {category["id"]: category["name"] for category in data["categories"]}

    crowns, canopy, n_canopy, n_outside = [], np.zeros(shape, dtype=bool), 0, 0
    for annotation in data["annotations"]:
        mask = _oam_annotation_mask(annotation, shape)
        name = names[annotation["category_id"]]
        if name == OAM_CANOPY:
            canopy |= mask
            n_canopy += 1
        elif name == OAM_TREE:
            crown = _crop_crown(mask)
            if crown is None:
                n_outside += 1
            else:
                crowns.append(crown)
    return EvalImage(
        dataset=ExternalDataset.OAM_TCD,
        image_id=image_id,
        group=group,
        rgb=rgb,
        gt=GroundTruth(crowns=crowns, image_shape=shape, ignore_mask=canopy, exhaustive=False),
        n_canopy_regions=n_canopy,
        n_references_outside=n_outside,
    )


def dataset_items(
    dataset: ExternalDataset, oam_sample: OamSample = OamSample.GROUPS
) -> list[tuple[str, str]]:
    """(image_id, group) of the images on disk; `oam_sample` only applies to OAM-TCD."""
    return neon_items()[0] if dataset is ExternalDataset.NEON else oam_items(oam_sample)[0]


def load_item(dataset: ExternalDataset, image_id: str, group: str) -> EvalImage:
    return (load_neon if dataset is ExternalDataset.NEON else load_oam_tcd)(image_id, group)


def load_rgb(dataset: ExternalDataset, image_id: str) -> np.ndarray:
    """RGB of one image, without its annotation (what the pipeline needs)."""
    path = (
        neon_rgb_path(image_id) if dataset is ExternalDataset.NEON
        else OAM_DIR / "images" / f"{image_id}.tif"
    )
    return _read_rgb(path)[0]


# Crown conversion


def _rings(geometry) -> list[list[list[float]]]:
    """Flattens the nested lists of one R `sf` geometry into its (n, 2) coordinate rings."""
    if isinstance(geometry, np.ndarray) and geometry.ndim == 2:
        return [geometry.tolist()]
    if isinstance(geometry, (list, tuple)):
        return [ring for part in geometry for ring in _rings(part)]
    return _rings(geometry.value) if hasattr(geometry, "value") else []


def convert_neon_crowns() -> int:
    """Downloads the R dataset and writes one JSON entry per crown; returns the crown count."""
    import rdata

    NEON_CROWNS_DIR.mkdir(parents=True, exist_ok=True)
    if not NEON_CROWNS_RDA.exists():
        urlretrieve(NEON_CROWNS_URL, NEON_CROWNS_RDA)
    converter = rdata.conversion.SimpleConverter(default_encoding="utf-8")
    table = converter.convert(rdata.parser.parse_file(NEON_CROWNS_RDA))["crown_polygons"]
    crowns = [
        {"indvdID": str(row.indvdID), "plotID": str(row.plotID), "siteID": str(row.siteID),
         "rings": _rings(row.geometry)}
        for row in table.itertuples()
    ]
    NEON_CROWNS_JSON.write_text(json.dumps(crowns))
    return len(crowns)


def main() -> None:
    n_crowns = convert_neon_crowns()
    logger.success(f"Saved {n_crowns} crowns to {NEON_CROWNS_JSON}")


if __name__ == "__main__":
    typer.run(main)
