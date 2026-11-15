"""
Loaders of the external datasets used to evaluate the pipeline.

    NEON      NeonTreeEvaluation evaluation images with their image-annotated crowns: the
              bounding boxes of `benchmark_annotations.csv`. Field-annotated crowns and
              field-collected stems are not used.
    OAM-TCD   tiles of one split. `tree` instances are the ground truth, `canopy` regions only
              feed the ignore rule, and the semantic mask shipped with the dataset (COCO
              panoptic style PNG, instance id encoded in RGB) is binarized: any non-background
              pixel is tree cover.
"""

from __future__ import annotations

from functools import lru_cache
import json
from pathlib import Path
import re

from loguru import logger
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from skimage.io import imread

from ..config import (
    NEON_ANNOTATIONS_CSV,
    NEON_EVAL_RGB_DIR,
    OAM_TCD_DIR,
    OAM_TCD_GROUPS_CSV,
    OAM_TCD_SEARCH_CSV,
)
from ..types.eval_images import NeonEvalImage, OamEvalImage
from ..types.external_dataset import ExternalDataset
from ..types.ground_truth import GTCrown
from ..types.oam_sample import OamSample

NEON_SITE_PATTERN = re.compile(r"(?:\d{4}_)?([A-Z]{4})_")  # SJER_054_2018, 2018_SJER_3_..._image_628
OAM_TREE = "tree"
OAM_CANOPY = "canopy"


def read_rgb(path: Path) -> np.ndarray:
    """First three bands of a raster as an (H, W, 3) uint8 array."""
    with rasterio.open(path) as src:
        return src.read([1, 2, 3]).transpose(1, 2, 0).astype(np.uint8, copy=False)


# NEON


@lru_cache(maxsize=1)
def neon_annotations() -> pd.DataFrame:
    """Image-annotated boxes; the index is the row in the CSV. Exact duplicate rows are dropped."""
    boxes = pd.read_csv(NEON_ANNOTATIONS_CSV)
    duplicated = boxes.duplicated()
    if duplicated.any():
        logger.warning(
            f"NEON: dropped {int(duplicated.sum())} exact duplicate row(s) of "
            f"{NEON_ANNOTATIONS_CSV.name}: {boxes[duplicated].to_dict('records')}"
        )
    return boxes[~duplicated]


def neon_site(image_id: str) -> str:
    match = NEON_SITE_PATTERN.match(image_id)
    if match is None:
        raise ValueError(f"Cannot read the NEON site from '{image_id}'")
    return match.group(1)


def neon_rgb_path(image_id: str) -> Path:
    return NEON_EVAL_RGB_DIR / f"{image_id}.tif"


def neon_items() -> list[tuple[str, str]]:
    """(image_id, site) of every annotated evaluation image on disk."""
    items = []
    for file_name in sorted(neon_annotations()["image_path"].unique()):
        image_id = Path(file_name).stem
        if neon_rgb_path(image_id).exists():
            items.append((image_id, neon_site(image_id)))
        else:
            logger.warning(f"NEON: '{file_name}' is annotated but not on disk; skipping.")
    return items


def load_neon(image_id: str) -> NeonEvalImage:
    boxes = neon_annotations()
    boxes = boxes[boxes["image_path"] == f"{image_id}.tif"]
    return NeonEvalImage(
        image_id=image_id,
        site=neon_site(image_id),
        rgb=read_rgb(neon_rgb_path(image_id)),
        boxes=boxes[["xmin", "ymin", "xmax", "ymax"]].to_numpy(dtype=float),
        box_ids=boxes.index.to_numpy(),
    )


# OAM-TCD


@lru_cache(maxsize=1)
def oam_metadata() -> pd.DataFrame:
    return pd.read_csv(OAM_TCD_DIR / "metadata.csv")


def oam_rgb_path(image_id: str) -> Path:
    return OAM_TCD_DIR / "images" / f"{image_id}.tif"


def _oam_on_disk(image_id: str) -> bool:
    return all(
        (OAM_TCD_DIR / folder / f"{image_id}{extension}").exists()
        for folder, extension in (("images", ".tif"), ("annotations", ".json"), ("masks", ".png"))
    )


def oam_items(sample: OamSample = OamSample.TEST) -> list[tuple[str, str]]:
    """
    (image_id, group) of the images of `sample` on disk, ordered by image id. The group is the
    biome index of the tile for the splits and the group of groups.csv for `GROUPS`. `TRAIN`
    leaves out the images of the parameter searches.
    """
    if sample is OamSample.GROUPS:
        table = pd.read_csv(OAM_TCD_GROUPS_CSV)[["image_id", "group"]]
    else:
        meta = oam_metadata()
        table = meta[meta["split"] == sample.value]
        if sample is OamSample.TRAIN and OAM_TCD_SEARCH_CSV.exists():
            table = table[~table["image_id"].isin(pd.read_csv(OAM_TCD_SEARCH_CSV)["image_id"])]
        table = table.assign(group=table["biome"])
    table = table.sort_values("image_id")
    items = [(str(row.image_id), str(row.group)) for row in table.itertuples()]
    missing = [image_id for image_id, _ in items if not _oam_on_disk(image_id)]
    if missing:
        logger.warning(f"OAM-TCD: {len(missing)} image(s) of '{sample}' not on disk: {missing}")
    return [item for item in items if item[0] not in set(missing)]


def _stratified_sample(items: list[tuple[str, str]], n: int, seed: int, key=None) -> list[str]:
    """
    `n` image ids of `items` ((image_id, group) pairs) drawn at random with a fixed seed,
    stratified by group: every group gets one image when `n` allows it and the rest is
    allocated in proportion to the group sizes (largest remainders). `key` orders the ids.
    """
    table = pd.DataFrame(items, columns=["image_id", "group"])
    if not 0 < n <= len(table):
        raise ValueError(f"n must be between 1 and {len(table)}, got {n}")
    counts = table["group"].value_counts().sort_index()
    allocation = pd.Series(1 if n >= len(counts) else 0, index=counts.index)
    room = counts - allocation
    quota = (n - allocation.sum()) * room / room.sum()
    allocation += np.floor(quota).astype(int)
    remainders = (quota - np.floor(quota)).sort_values(ascending=False, kind="stable")
    for group in remainders.index[: n - allocation.sum()]:
        allocation[group] += 1

    rng = np.random.default_rng(seed)
    chosen = []
    for group, size in allocation.items():
        ids = sorted(table.loc[table["group"] == group, "image_id"], key=key)
        chosen.extend(rng.choice(ids, size=int(size), replace=False).tolist())
    return sorted(chosen, key=key)


def oam_stratified_sample(n: int, seed: int = 0, sample: OamSample = OamSample.TEST) -> list[str]:
    """
    `n` image ids of `sample`, stratified by biome (see `_stratified_sample`). Deterministic
    for a given (n, seed, sample).
    """
    return _stratified_sample(oam_items(sample), n, seed, key=int)


def neon_stratified_sample(n: int, seed: int = 0) -> list[str]:
    """
    `n` annotated NEON image ids, stratified by site (see `_stratified_sample`). Deterministic
    for a given (n, seed).
    """
    return _stratified_sample(neon_items(), n, seed)


def decode_uncompressed_rle(segmentation: dict) -> np.ndarray:
    """COCO uncompressed RLE: alternating background/foreground runs, column-major."""
    height, width = segmentation["size"]
    counts = np.asarray(segmentation["counts"], dtype=np.int64)
    values = np.arange(counts.size) % 2 == 1
    return np.repeat(values, counts).reshape((height, width), order="F")


def _annotation_mask(annotation: dict, shape: tuple[int, int]) -> np.ndarray:
    """Polygons (pixel-centre rule, parts united) or RLE of one COCO annotation."""
    segmentation = annotation["segmentation"]
    if isinstance(segmentation, dict):
        return decode_uncompressed_rle(segmentation)
    polygons = [
        {"type": "Polygon", "coordinates": [np.asarray(part, dtype=float).reshape(-1, 2).tolist()]}
        for part in segmentation
        if len(part) >= 6
    ]
    if not polygons:
        return np.zeros(shape, dtype=bool)
    return rasterize(
        [(polygon, 1) for polygon in polygons], out_shape=shape, dtype="uint8", all_touched=False
    ).astype(bool)


def _crop_crown(mask: np.ndarray) -> GTCrown | None:
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    if rows.size == 0:
        return None
    r0, r1, c0, c1 = int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1
    return GTCrown(bbox=(r0, c0, r1, c1), mask=mask[r0:r1, c0:c1].copy(), is_box=False)


def load_oam_semantic(image_id: str) -> np.ndarray:
    """Binarized semantic mask: True where the PNG differs from the background (0, 0, 0)."""
    png = imread(OAM_TCD_DIR / "masks" / f"{image_id}.png")
    return png.reshape(png.shape[0], png.shape[1], -1).any(axis=-1)


def load_oam(image_id: str) -> OamEvalImage:
    meta = oam_metadata()
    biome_id = int(meta.loc[meta["image_id"] == int(image_id), "biome"].iloc[0])
    rgb = read_rgb(oam_rgb_path(image_id))
    shape = rgb.shape[:2]
    data = json.loads((OAM_TCD_DIR / "annotations" / f"{image_id}.json").read_text())
    names = {category["id"]: category["name"] for category in data["categories"]}

    trees, tree_ids, empty_ids = [], [], []
    canopy = np.zeros(shape, dtype=bool)
    for annotation in data["annotations"]:
        name = names[annotation["category_id"]]
        if name not in (OAM_TREE, OAM_CANOPY):
            continue
        mask = _annotation_mask(annotation, shape)
        if name == OAM_CANOPY:
            canopy |= mask
            continue
        crown = _crop_crown(mask)
        if crown is None:
            empty_ids.append(annotation["id"])
        else:
            trees.append(crown)
            tree_ids.append(int(annotation["id"]))
    if empty_ids:
        logger.warning(
            f"OAM-TCD {image_id}: discarded {len(empty_ids)} tree annotation(s) that rasterize "
            f"to 0 px (COCO ids {empty_ids})"
        )
    return OamEvalImage(
        image_id=image_id,
        biome_id=biome_id,
        rgb=rgb,
        trees=trees,
        tree_ids=tree_ids,
        canopy=canopy,
        semantic=load_oam_semantic(image_id),
        n_empty_trees=len(empty_ids),
    )


# Shared with pipeline.py


def dataset_items(
    dataset: ExternalDataset, oam_sample: OamSample = OamSample.TEST
) -> list[tuple[str, str]]:
    """(image_id, group) of the images on disk; `oam_sample` only applies to OAM-TCD."""
    return neon_items() if dataset is ExternalDataset.NEON else oam_items(oam_sample)


def load_rgb(dataset: ExternalDataset, image_id: str) -> np.ndarray:
    """RGB of one image, without its annotation (what the pipeline needs)."""
    path = neon_rgb_path(image_id) if dataset is ExternalDataset.NEON else oam_rgb_path(image_id)
    return read_rgb(path)
