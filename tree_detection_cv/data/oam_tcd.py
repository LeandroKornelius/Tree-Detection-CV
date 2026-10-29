"""
Reading the OAM-TCD tiles written by data.download_oam_tcd (Veitch-Michaelis et al., 2024).

    data/external/oam_tcd/
        selection.csv                 tiles chosen for the experiments (image_id, biome_name, ...)
        images/{image_id}.tif         RGB, 2048 x 2048, 10 cm/px
        annotations/{image_id}.json   COCO instance annotations of the tile

Reference built from the COCO annotations:
    tree_labels   one integer per individual crown (category "tree"), 0 elsewhere. Where two
                  polygons overlap, the smaller crown is drawn last and keeps the pixels.
    canopy_mask   groups of crowns annotated as one region (category "canopy"): they have no
                  individual outlines, so segments lying there are neither hits nor false
                  positives (ignore region).
    cover_mask    tree | canopy: reference for the vegetation (tree cover) mask.
    nodata_mask   R = G = B = 0 (outside the orthomosaic).

COCO segmentations may be polygons or RLE (uncompressed `counts` list, or the compressed string
of pycocotools); both are decoded here without pycocotools.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
import json
from pathlib import Path

import numpy as np
from skimage.draw import polygon as draw_polygon

from .download_oam_tcd import CANOPY_ID, GSD_M, OAM_DIR, TREE_ID


# ── COCO decoding ─────────────────────────────────────────────────────────────

def _rle_from_string(s: str) -> list[int]:
    """pycocotools' compressed RLE string (maskApi.c rleFrString) -> run lengths."""
    counts, p, m = [], 0, 0
    data = s.encode() if isinstance(s, str) else s
    while p < len(data):
        x, k, more = 0, 0, True
        while more:
            c = data[p] - 48
            x |= (c & 0x1F) << (5 * k)
            more = bool(c & 0x20)
            p += 1
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        if m > 2:
            x += counts[m - 2]
        counts.append(x)
        m += 1
    return counts


def rle_to_mask(rle: dict) -> np.ndarray:
    """COCO RLE (column-major runs, starting with 0s) -> bool (h, w)."""
    h, w = rle["size"]
    counts = rle["counts"]
    if isinstance(counts, (str, bytes)):
        counts = _rle_from_string(counts)
    flat = np.zeros(h * w, dtype=bool)
    pos, value = 0, False
    for n in counts:
        if value:
            flat[pos:pos + n] = True
        pos += n
        value = not value
    return flat.reshape((w, h)).T


def segmentation_to_mask(seg, height: int, width: int) -> np.ndarray:
    """Polygon list or RLE dict -> bool (height, width)."""
    if isinstance(seg, dict):
        if isinstance(seg.get("counts"), list) and seg.get("size") is None:
            seg = {**seg, "size": [height, width]}
        return rle_to_mask(seg)
    mask = np.zeros((height, width), dtype=bool)
    for poly in seg or []:
        xy = np.asarray(poly, dtype=float).reshape(-1, 2)
        if len(xy) >= 3:
            rr, cc = draw_polygon(xy[:, 1], xy[:, 0], shape=(height, width))
            mask[rr, cc] = True
    return mask


# ── tiles ─────────────────────────────────────────────────────────────────────

def read_rgb(path: Path) -> np.ndarray:
    """(H, W, 3) uint8; rasterio when available (JPEG-compressed GeoTIFF), else tifffile/PIL."""
    try:
        import rasterio

        with rasterio.open(path) as src:
            return np.moveaxis(src.read([1, 2, 3]), 0, -1).astype(np.uint8)
    except ImportError:
        pass
    try:
        import tifffile

        a = tifffile.imread(path)
    except Exception:  # noqa: BLE001 - compressed TIFF without imagecodecs
        from PIL import Image

        a = np.asarray(Image.open(path))
    a = np.asarray(a)
    if a.ndim == 3 and a.shape[0] in (3, 4) and a.shape[-1] not in (3, 4):
        a = np.moveaxis(a, 0, -1)
    return a[..., :3].astype(np.uint8)


@dataclass(frozen=True)
class TileReference:
    tree_labels: np.ndarray
    canopy_mask: np.ndarray
    nodata_mask: np.ndarray

    @property
    def cover_mask(self) -> np.ndarray:
        return (self.tree_labels > 0) | self.canopy_mask

    @property
    def n_trees(self) -> int:
        return int(len(np.unique(self.tree_labels[self.tree_labels > 0])))


def read_reference(annotation_path: Path, height: int, width: int,
                   rgb: np.ndarray | None = None) -> TileReference:
    coco = json.loads(Path(annotation_path).read_text())
    anns = coco.get("annotations", coco) if isinstance(coco, dict) else coco
    trees = []
    canopy = np.zeros((height, width), dtype=bool)
    for a in anns:
        m = segmentation_to_mask(a.get("segmentation"), height, width)
        if not m.any():
            continue
        if a.get("category_id") == TREE_ID and not a.get("iscrowd", 0):
            trees.append(m)
        elif a.get("category_id") in (CANOPY_ID, TREE_ID):   # canopy groups and crowd trees
            canopy |= m
    labels = np.zeros((height, width), dtype=np.int32)
    for k, m in enumerate(sorted(trees, key=lambda m: -int(m.sum())), start=1):
        labels[m] = k                                         # smaller crowns drawn last
    nodata = (rgb.sum(axis=-1) == 0) if rgb is not None else np.zeros((height, width), bool)
    return TileReference(labels, canopy & (labels == 0), nodata)


@lru_cache(maxsize=2)
def tile_rgb(oam_dir: str, image_id: int) -> np.ndarray:
    return read_rgb(next((Path(oam_dir) / "images").glob(f"{image_id}.*")))


@lru_cache(maxsize=2)
def tile_reference(oam_dir: str, image_id: int) -> TileReference:
    rgb = tile_rgb(oam_dir, image_id)
    return read_reference(Path(oam_dir) / "annotations" / f"{image_id}.json", rgb.shape[0],
                          rgb.shape[1], rgb)


def tile_tree_labels(oam_dir: str, image_id: int) -> np.ndarray:
    return tile_reference(oam_dir, image_id).tree_labels


def _no_raster(_index):
    return None


def downloaded_tiles(oam_dir: Path = OAM_DIR) -> "pd.DataFrame":  # noqa: F821
    """Rows of selection.csv whose image and annotations are on disk."""
    import pandas as pd

    sel = pd.read_csv(Path(oam_dir) / "selection.csv")
    ok = [any((Path(oam_dir) / "images").glob(f"{int(i)}.*"))
          and (Path(oam_dir) / "annotations" / f"{int(i)}.json").exists() for i in sel["image_id"]]
    return sel[ok].reset_index(drop=True)


def tile_samples(oam_dir: Path = OAM_DIR, limit: int | None = None):
    """One experiments.samples.Sample per downloaded tile (RGB only; reference = tree crowns)."""
    from ..experiments.samples import Sample

    rows = downloaded_tiles(oam_dir)
    if limit:
        rows = rows.head(limit)
    root = str(Path(oam_dir).resolve())
    return [Sample(f"oam/{int(r.image_id)}", str(getattr(r, "biome_name", "unknown")),
                   partial(tile_rgb, root, int(r.image_id)), _no_raster,
                   load_reference=partial(tile_tree_labels, root, int(r.image_id)))
            for r in rows.itertuples(index=False)]


def px_from_m2(area_m2: float) -> int:
    return int(round(area_m2 / GSD_M ** 2))
