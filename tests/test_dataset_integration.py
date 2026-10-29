"""End to end on a tiny dataset in the real layout: <type>/<split>/images/<name><suffix><ext> + manifest."""

import numpy as np
import pandas as pd
import pytest
from PIL import Image
import tifffile

from tree_detection_cv.data.diagnose import diagnose_pair
from tree_detection_cv.experiments.config import PipelineConfig
from tree_detection_cv.experiments.samples import samples_from_dataset
from tree_detection_cv.experiments.stages import StagePipeline
from tree_detection_cv.experiments.synthetic import make_scene
from tree_detection_cv.types.slic_params import SlicParams
from tree_detection_cv.types.vegetation_index import VegetationIndex


@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("dataset_stratified")
    rows = []
    for i, (scene_type, split) in enumerate([("mata_densa", "train"), ("rua_e_mata", "valid")]):
        s = make_scene(size=128, n_crowns=4, seed=10 + i)
        base = f"DJI_000{i}"
        for folder, suffix, ext, data in [("rgb", "_D", ".jpg", s.rgb),
                                          ("ndvi", "_NDVI", ".tif", s.encode_uint8(s.ndvi)),
                                          ("ndre", "_NDRE", ".tif", s.encode_uint8(s.ndre))]:
            d = root / folder / split / "images"
            d.mkdir(parents=True, exist_ok=True)
            if ext == ".jpg":
                Image.fromarray(data).save(d / f"{base}{suffix}{ext}", quality=95)
            else:
                tifffile.imwrite(d / f"{base}{suffix}{ext}", data)
        rows.append({"filename": f"{base}_D", "scene_type": scene_type, "in_report_subset": True, "notes": "" if i else "ok"})  # one empty cell: regression for NaN notes
    manifest = root / "manifest.csv"
    pd.DataFrame(rows).to_csv(manifest, index=False)
    return root, manifest


def test_samples_follow_manifest_and_pairing(tiny_dataset):
    root, manifest = tiny_dataset
    samples = list(samples_from_dataset(dataset_dir=root, manifest_path=manifest))
    assert [(s.id, s.scene_type) for s in samples] == [("DJI_0000", "mata_densa"), ("DJI_0001", "rua_e_mata")]
    ndvi = samples[0].vegetation_index(VegetationIndex.NDVI)
    assert ndvi.dtype == np.float32 and -1 <= ndvi.min() and ndvi.max() <= 1
    assert samples[0].load_raster(VegetationIndex.NDRE) is not None


def test_stages_run_on_dataset_records(tiny_dataset, tmp_path):
    root, manifest = tiny_dataset
    pipe = StagePipeline()
    for s in samples_from_dataset(dataset_dir=root, manifest_path=manifest):
        st = pipe.superpixels(s, PipelineConfig(slic=SlicParams(input="lab_ndvi", target_area=200)))
        assert st.info["n_effective"] > 1


def test_diagnose_on_dataset_rasters(tiny_dataset):
    root, manifest = tiny_dataset
    s = next(samples_from_dataset(dataset_dir=root, manifest_path=manifest))
    row = diagnose_pair(s.load_rgb(), s.load_raster(VegetationIndex.NDVI), "ndvi")
    assert row["ndvi_problem"] == "" and row["ndvi_dtype"] == "uint8"
