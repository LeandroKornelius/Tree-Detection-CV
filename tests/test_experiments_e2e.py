"""End to end: the CLI runs E0 (reduced grid) and E1-E5 on a small dataset in the real layout and
writes metrics, manifest and report for each experiment. Slow (~1-2 min)."""

import json

import pandas as pd
import pytest
from typer.testing import CliRunner

from fake_dataset import write_fake_dataset
from tree_detection_cv.experiments import common, e0_synthetic as e0
from tree_detection_cv.experiments.__main__ import app


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("e2e")
    dataset, manifest = write_fake_dataset(root / "dataset", per_scene=2, size=192)
    out, cache = root / "out", root / "cache"
    mp = pytest.MonkeyPatch()
    for name, value in {"DEPTHS": (0.0, 15.0), "STEPS": (0.0,), "CHROMAS": (3.0,), "SEEDS": (0, 1),
                        "SIZE": 160, "SCALES": (200, 400, 800, 1600)}.items():
        mp.setattr(e0, name, value)
    mp.setattr(e0, "METHODS", {k: v for k, v in e0.METHODS.items()
                               if k in ("none", "rag_c3", "boundary_s3", "persistence_h1.5", "persistence_h6")})
    mp.setattr(common, "E0_DIR", out / e0.NAME)
    args = ["--out-root", str(out), "--cache-dir", str(cache)]
    data = ["--dataset-dir", str(dataset), "--manifest", str(manifest)]
    result = CliRunner().invoke(app, ["run", "e0", *args], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    result = CliRunner().invoke(app, ["run", "e1", "e1b", "e2", "e3", "e4", "e5", *args, *data], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    yield out
    mp.undo()


@pytest.mark.parametrize("name", ["e0_synthetic", "e1_mask", "e1b_rgb_fallback", "e2_slic_input", "e3_scale", "e4_fusion", "e5_stability"])
def test_every_experiment_writes_its_outputs(runs, name):
    d = runs / name
    assert (d / "report.html").stat().st_size > 10_000                 # tables + embedded figures
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["hypotheses"] and manifest["decision_rule"] and manifest["configs"]
    assert "numpy" in manifest["versions"]


def test_split_and_registration_are_recorded(runs):
    manifest = json.loads((runs / "e1_mask" / "manifest.json").read_text(encoding="utf-8"))
    splits = pd.DataFrame(manifest["samples"])
    assert (splits.groupby("scene")["split"].apply(lambda s: (s == "calibration").sum()) == 1).all()
    # the fake rasters are shifted by (-2, +3) px: registration finds the inverse correction
    dy, dx = zip(*[(sh[1], sh[2]) for s in manifest["samples"] for sh in s["shifts"] if sh[0] == "NDVI"])
    assert pd.Series(dy).median() == pytest.approx(2.0, abs=0.5)
    assert pd.Series(dx).median() == pytest.approx(-3.0, abs=0.5)


def test_e1_ranks_every_candidate_on_calibration(runs):
    original = pd.read_csv(runs / "e1_mask" / "ranking_calibration_original.csv")
    amended = pd.read_csv(runs / "e1_mask" / "ranking_calibration.csv")
    metrics = pd.read_csv(runs / "e1_mask" / "metrics.csv")
    assert set(original["config"]) == set(metrics["config"])
    assert set(amended["config"]) <= set(original["config"])
    assert original["mean_rank"].is_monotonic_increasing
    assert {"NDVI/pooled-Otsu", "NDVI/T=0 (crown)", "ExG/Otsu", "NDVI/Local"} <= set(original["config"])
    manifest = json.loads((runs / "e1_mask" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["amendment"]["amended_winner"] == amended["config"].iloc[0]


def test_e3_records_the_chosen_area_and_reason(runs):
    manifest = json.loads((runs / "e3_scale" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["chosen_area"] in manifest["areas"] or manifest["chosen_area"] > 0
    assert manifest["chosen_area_reason"]


def test_e4_uses_e0_results(runs):
    manifest = json.loads((runs / "e4_fusion" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["families"].startswith("retidas no E0")
    assert set(manifest["configs"]) <= set(e0.METHODS) | {"none"}


def test_e5_compares_perturbations_with_design_choices(runs):
    df = pd.read_csv(runs / "e5_stability" / "metrics.csv")
    assert {"brightness", "noise", "no_registration"} <= set(df["perturbation"])
    assert df["nvi_fusion"].between(0, 1).all() and df["mask_iou"].between(0, 1).all()
    nr = df[df["perturbation"] == "no_registration"]
    br = df[df["perturbation"] == "brightness"]
    assert nr["mask_iou"].median() < br["mask_iou"].median()          # NDVI mask moves, RGB does not
    assert (runs / "e5_stability" / "pooled_threshold_loso.csv").exists()


def test_e1b_measures_agreement_with_the_ndvi_mask(runs):
    df = pd.read_csv(runs / "e1b_rgb_fallback" / "metrics.csv")
    assert set(df["index"]) <= {"NGRDI", "VARI", "ExG"}
    for col in ("iou_vs_ndvi", "recall", "precision"):
        assert df[col].dropna().between(0, 1).all()
    ranking = pd.read_csv(runs / "e1b_rgb_fallback" / "ranking_calibration.csv")
    assert ranking["mean_rank"].is_monotonic_increasing
