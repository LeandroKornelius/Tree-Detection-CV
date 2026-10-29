"""A few synthetic tiles in the layout written by data.download_oam_tcd, for tests of E6."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from skimage import measure
import tifffile

from tree_detection_cv.data.download_oam_tcd import CANOPY_ID, TREE_ID
from tree_detection_cv.experiments.synthetic import CanopySpec, make_canopy


def rle_encode(mask: np.ndarray, compressed: bool = True):
    """COCO RLE (column-major, starting with zeros); compressed = pycocotools' string form."""
    flat = mask.T.ravel().astype(np.uint8)
    edges = np.r_[0, np.flatnonzero(flat[1:] != flat[:-1]) + 1, flat.size]
    out = [int(r) for r in np.diff(edges)]
    if flat.size and flat[0] == 1:
        out = [0] + out
    if not compressed:
        return {"size": list(mask.shape), "counts": out}
    s = bytearray()
    for i, x in enumerate(out):
        if i > 2:
            x -= out[i - 2]
        more = True
        while more:
            c = x & 0x1F
            x >>= 5
            more = (x != -1) if (c & 0x10) else (x != 0)
            if more:
                c |= 0x20
            s.append(c + 48)
    return {"size": list(mask.shape), "counts": s.decode()}


def write_fake_oam(root: Path, n_tiles: int = 3, size: int = 192) -> Path:
    rows = []
    for t in range(n_tiles):
        sc = make_canopy(CanopySpec(size=size, valley_depth=12.0, max_crowns=14, packing=1.0, seed=300 + t))
        image_id = 1000 + t
        (root / "images").mkdir(parents=True, exist_ok=True)
        (root / "annotations").mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(root / "images" / f"{image_id}.tif", sc.rgb)
        anns, ids = [], [i for i in np.unique(sc.gt) if i > 0]
        for k, i in enumerate(ids):
            m = sc.gt == i
            if k == 0:              # one crown annotated as a group: ignore region
                anns.append({"id": len(anns) + 1, "category_id": CANOPY_ID, "iscrowd": 0,
                             "segmentation": rle_encode(m), "area": int(m.sum())})
            elif k % 2:             # polygons for half of the crowns, RLE for the other half
                contour = max(measure.find_contours(np.pad(m, 1).astype(float), 0.5), key=len) - 1
                poly = np.fliplr(contour).ravel().tolist()
                anns.append({"id": len(anns) + 1, "category_id": TREE_ID, "iscrowd": 0,
                             "segmentation": [poly], "area": int(m.sum())})
            else:
                anns.append({"id": len(anns) + 1, "category_id": TREE_ID, "iscrowd": 0,
                             "segmentation": rle_encode(m, compressed=bool(k % 4)), "area": int(m.sum())})
        coco = {"images": [{"id": image_id, "width": size, "height": size}], "annotations": anns}
        (root / "annotations" / f"{image_id}.json").write_text(json.dumps(coco))
        rows.append({"image_id": image_id, "biome_name": ["Cerrado", "Miombo"][t % 2], "split": "test",
                     "width": size, "height": size})
    pd.DataFrame(rows).to_csv(root / "selection.csv", index=False)
    return root
