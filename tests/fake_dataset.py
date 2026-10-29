"""A small dataset in the real on-disk layout, for end-to-end tests of the experiments.

    <root>/{rgb,ndvi,ndre}/<split>/images/<name>{_D.jpg,_NDVI.tif,_NDRE.tif} + manifest.csv

Scenes are synthetic canopies (experiments.synthetic.make_canopy); the multispectral rasters are
shifted by a known offset with respect to the RGB, as in the real flights, so registration has
something to find.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage as ndi
import tifffile

from tree_detection_cv.experiments.synthetic import CanopySpec, make_canopy

SCENES = ("mata_densa", "rua_e_mata", "copas_isoladas")


def write_fake_dataset(root: Path, per_scene: int = 2, size: int = 256,
                       shift: tuple[float, float] = (-2.0, 3.0)) -> tuple[Path, Path]:
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, scene_type in enumerate(SCENES):
        for j in range(per_scene):
            spec = CanopySpec(size=size, valley_depth=10.0, brightness_sd=4.0, seed=100 + 10 * k + j,
                              packing=0.85 if scene_type == "mata_densa" else 1.3,
                              max_crowns=60 if scene_type == "mata_densa" else 12)
            s = make_canopy(spec)
            base, split = f"DJI_{k}{j:03d}", ("train", "valid")[j % 2]
            moved = {n: ndi.shift(v, shift, order=1, mode="nearest") for n, v in (("ndvi", s.ndvi), ("ndre", s.ndre))}
            for folder, suffix, ext, data in [("rgb", "_D", ".jpg", s.rgb),
                                              ("ndvi", "_NDVI", ".tif", s.encode_uint8(moved["ndvi"])),
                                              ("ndre", "_NDRE", ".tif", s.encode_uint8(moved["ndre"]))]:
                d = root / folder / split / "images"
                d.mkdir(parents=True, exist_ok=True)
                if ext == ".jpg":
                    Image.fromarray(data).save(d / f"{base}{suffix}{ext}", quality=95)
                else:
                    tifffile.imwrite(d / f"{base}{suffix}{ext}", data)
            rows.append({"filename": f"{base}_D", "scene_type": scene_type, "in_report_subset": True,
                         "notes": ""})
    manifest = root / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return root, manifest


if __name__ == "__main__":
    import sys

    print(write_fake_dataset(Path(sys.argv[1])))
