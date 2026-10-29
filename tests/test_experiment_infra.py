import json

import numpy as np
import pandas as pd
import pytest

from tree_detection_cv.experiments.config import PipelineConfig
from tree_detection_cv.experiments.perturb import perturb
from tree_detection_cv.experiments.report import Report, gallery, line_plot
from tree_detection_cv.experiments.runner import Job, mask_job_metrics, run_jobs, segmentation_job_metrics, write_manifest
from tree_detection_cv.experiments.splits import CALIBRATION, TEST, assign_split
from tree_detection_cv.experiments.stats import describe, friedman, holm, pairwise_wilcoxon
from tree_detection_cv.experiments.synthetic import make_scene
from tree_detection_cv.types.slic_params import SlicParams


@pytest.fixture(scope="module")
def samples():
    out = []
    for i, scene_type in enumerate(["dense", "dense", "dense", "open", "open", "open"]):
        out.append(make_scene(size=128, n_crowns=5, seed=20 + i).as_sample(f"syn/{i}", scene_type))
    return out


def test_split_is_deterministic_and_per_scene(samples):
    a, b = assign_split(samples), assign_split(samples)
    assert a == b
    calib = [s.scene_type for s in samples if a[s.id] == CALIBRATION]
    assert sorted(calib) == ["dense", "open"]
    assert sum(v == TEST for v in a.values()) == 4


def test_perturbation_changes_id_and_rgb_only(samples):
    s = samples[0]
    p = perturb(s, "brightness", 1.1)
    assert p.id != s.id and p.cache_id != s.cache_id
    assert (p.load_rgb().astype(int) >= s.load_rgb().astype(int)).all()
    assert p.load_raster is s.load_raster
    n1, n2 = perturb(s, "noise", 2.0, seed=0).load_rgb(), perturb(s, "noise", 2.0, seed=0).load_rgb()
    np.testing.assert_array_equal(n1, n2)                  # seeded


@pytest.mark.parametrize("n_jobs", [1, 2])
def test_runner_inline_and_parallel_agree(samples, tmp_path, n_jobs):
    cfg = PipelineConfig(slic=SlicParams(target_area=500))
    jobs = [Job(s, "base", cfg, "superpixels") for s in samples[:3]]
    df = run_jobs(jobs, tmp_path / f"cache{n_jobs}", segmentation_job_metrics, n_jobs=n_jobs)
    assert len(df) == 3 and {"ev_lab", "boundary_contrast", "n_segments", "key"} <= set(df.columns)
    ref = run_jobs(jobs, None, segmentation_job_metrics, n_jobs=1)
    np.testing.assert_allclose(df.sort_values("image")["ev_lab"], ref.sort_values("image")["ev_lab"])


def test_mask_jobs(samples):
    df = run_jobs([Job(s, "m", PipelineConfig(), "mask") for s in samples[:2]], None, mask_job_metrics)
    assert {"vegetation_fraction", "edge_density", "threshold"} <= set(df.columns)


def test_manifest_records_everything(samples, tmp_path):
    split = assign_split(samples)
    path = write_manifest(tmp_path, "E-test", ["H1: x"], "rule", {"base": PipelineConfig()}, samples, split)
    m = json.loads(path.read_text(encoding="utf-8"))
    assert m["hypotheses"] == ["H1: x"] and "base" in m["configs"]
    assert len(m["samples"]) == len(samples) and "numpy" in m["versions"]


def test_stats_on_a_known_effect():
    rng = np.random.default_rng(0)
    rows = []
    for img in range(18):
        base = rng.normal()
        for cfg, shift in (("a", 0.0), ("b", 0.0), ("c", 1.0)):
            rows.append({"image": img, "config": cfg, "v": base + shift + 0.1 * rng.normal()})
    df = pd.DataFrame(rows)
    f = friedman(df, "v")
    assert f["p"] < 0.001 and 0 < f["kendall_w"] <= 1
    pw = pairwise_wilcoxon(df, "v", reference="a")
    c = pw.set_index("a").loc["c"]
    assert c["p_holm"] < 0.01 and c["ci95_low"] > 0.5 and c["rank_biserial"] == pytest.approx(1.0)
    b = pw.set_index("a").loc["b"]
    assert b["ci95_low"] < 0 < b["ci95_high"]
    assert describe(df, "v", ["config"]).loc["c", "n"] == 18


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_report_is_self_contained(samples, tmp_path):
    s = samples[0]
    rgb = s.rgb_unit()
    labels = (np.arange(rgb.shape[1]) // 32 + 1)[None, :] * np.ones((rgb.shape[0], 1), int)
    rep = Report("Teste", tmp_path / "r.html", "sub")
    rep.heading("h").text("a\n\nb", box=True).bullets(["x"]).table(pd.DataFrame({"a": [1.0]}), "t")
    rep.figure(gallery([("img", rgb)], ["c1", "c2"], {("img", "c1"): labels, ("img", "c2"): labels > 2}), "g")
    rep.figure(line_plot(pd.DataFrame({"x": [1, 2, 1, 2], "y": [1, 2, 2, 3], "h": ["a", "a", "b", "b"]}), "x", "y", "h"))
    html = rep.write().read_text(encoding="utf-8")
    assert html.count("data:image/png;base64,") == 2 and "<table" in html


_calls = []


def _counting_metrics(pipe, job, stage):
    _calls.append(job.sample.id)
    return {"n": np.int64(stage.arrays["labels"].max()), "f": np.float32(0.5)}


def test_metric_rows_are_cached_with_plain_types(samples, tmp_path):
    cfg = PipelineConfig(slic=SlicParams(target_area=400))
    jobs = [Job(s, "a", cfg) for s in samples[:2]]
    _calls.clear()
    first = run_jobs(jobs, tmp_path, _counting_metrics)
    assert len(_calls) == 2
    second = run_jobs(jobs, tmp_path, _counting_metrics)
    assert len(_calls) == 2                                      # served from the cache
    pd.testing.assert_frame_equal(first.drop(columns=["stage_s", "metrics_s"]),
                                  second.drop(columns=["stage_s", "metrics_s"]))
    assert isinstance(second["n"].iloc[0], (int, np.integer))    # not the string "5"
    run_jobs([Job(samples[0], "a", cfg, extra={"perturbation": "x"})], tmp_path, _counting_metrics)
    assert len(_calls) == 3                                      # different extras: recomputed
