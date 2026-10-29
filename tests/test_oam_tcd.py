"""OAM-TCD reading (COCO polygons and RLE) and the E6 experiment end to end on fake tiles."""

import json

import numpy as np
import pandas as pd
import pytest
from typer.testing import CliRunner

from fake_oam import rle_encode, write_fake_oam
from tree_detection_cv.data.oam_tcd import read_reference, rle_to_mask, segmentation_to_mask, tile_samples
from tree_detection_cv.experiments.e6_oam_tcd import assign_tile_split, crowns_only

rng = np.random.default_rng(0)


@pytest.mark.parametrize("compressed", [False, True])
def test_rle_roundtrip(compressed):
    for _ in range(20):
        m = rng.random((37, 23)) > rng.uniform(0.1, 0.9)
        assert np.array_equal(rle_to_mask(rle_encode(m, compressed)), m)
    first_pixel_set = np.zeros((5, 4), bool)
    first_pixel_set[0, 0] = True
    assert np.array_equal(rle_to_mask(rle_encode(first_pixel_set, compressed)), first_pixel_set)


def test_polygon_rasterisation():
    m = segmentation_to_mask([[2, 2, 8, 2, 8, 6, 2, 6]], 10, 12)       # x, y pairs
    assert m[3, 4] and not m[8, 4] and m.sum() == pytest.approx(6 * 4 + 6 + 4 + 1, abs=12)


def test_reference_from_fake_tiles(tmp_path):
    root = write_fake_oam(tmp_path / "oam", n_tiles=2, size=128)
    ann = json.loads((root / "annotations" / "1000.json").read_text())
    ref = read_reference(root / "annotations" / "1000.json", 128, 128)
    n_trees = sum(a["category_id"] == 2 for a in ann["annotations"])
    assert ref.n_trees == n_trees and ref.canopy_mask.any()
    assert not (ref.canopy_mask & (ref.tree_labels > 0)).any()
    samples = tile_samples(root)
    assert [s.id for s in samples] == ["oam/1000", "oam/1001"]
    assert samples[0].load_rgb().shape == (128, 128, 3) and samples[0].load_raster("NDVI") is None


def test_segments_in_canopy_groups_are_ignored():
    labels = np.array([[1, 1, 2, 2], [1, 1, 2, 2]])
    canopy = np.array([[0, 0, 1, 1], [0, 0, 1, 0]], bool)
    assert crowns_only(labels, canopy).tolist() == [[1, 1, 0, 0], [1, 1, 0, 0]]


def test_tile_split_is_per_ecoregion_and_deterministic():
    class S:
        def __init__(self, i, scene):
            self.id, self.scene_type = i, scene
    samples = [S(f"oam/{i}", "A" if i < 6 else "B") for i in range(9)]
    split = assign_tile_split(samples)
    assert split == assign_tile_split(samples)
    by = pd.Series(split).groupby(lambda i: "A" if int(i.split("/")[1]) < 6 else "B").apply(
        lambda s: (s == "calibration").sum())
    assert by["A"] == 2 and by["B"] == 1


def test_e6_runs_end_to_end(tmp_path, monkeypatch):
    from tree_detection_cv.experiments import e6_oam_tcd as e6
    from tree_detection_cv.experiments.__main__ import app

    root = write_fake_oam(tmp_path / "oam", n_tiles=4, size=160)
    monkeypatch.setattr(e6, "AREAS", (300, 600))
    monkeypatch.setattr(e6, "FUSIONS", {k: v for k, v in e6.FUSIONS.items()
                                        if k in ("none", "persistence_h0.25", "rag_c3")})
    monkeypatch.setattr(e6, "TRANSFER", ("area_300", "persistence_h0.25"))
    r = CliRunner().invoke(app, ["run", "e6", "--oam-dir", str(root), "--out-root", str(tmp_path / "out"),
                                 "--cache-dir", str(tmp_path / "cache")], catch_exceptions=False)
    assert r.exit_code == 0, r.output
    d = tmp_path / "out" / "e6_oam_tcd"
    seg = pd.read_csv(d / "metrics_segmentation.csv")
    assert {"gt_f1", "gt_best_iou_mean", "global_score"} <= set(seg.columns)
    assert seg["gt_f1"].between(0, 1).all()
    none = seg[seg["config"] == "area_300|none"]["gt_best_iou_mean"].median()
    pers = seg[seg["config"] == "area_300|persistence_h0.25"]["gt_best_iou_mean"].median()
    assert pers > none                       # well-separated synthetic crowns: fusion helps
    mask = pd.read_csv(d / "metrics_mask.csv")
    assert mask["iou_cover"].between(0, 1).all() and "sem máscara" in set(mask["config"])
    assert (d / "report.html").stat().st_size > 10_000


def test_tile_split_always_has_a_calibration_tile():
    class S:
        def __init__(self, i, scene):
            self.id, self.scene_type = i, scene
    split = assign_tile_split([S("oam/1", "A"), S("oam/2", "B")])
    assert sorted(split.values()) == ["calibration", "test"]
