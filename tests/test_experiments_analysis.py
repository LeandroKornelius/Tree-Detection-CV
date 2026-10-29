"""Analysis helpers of the experiments (E0 validity rules, ESP, selections) and their inputs."""

import numpy as np
import pandas as pd
import pytest

from tree_detection_cv.experiments import common, e0_synthetic as e0, e3_scale as e3
from tree_detection_cv.experiments.cache import StageCache
from tree_detection_cv.experiments.synthetic import CanopySpec
from tree_detection_cv.features.vegetation_mask import pooled_threshold
from tree_detection_cv.segmentation.fusion import maxcov

rng = np.random.default_rng(0)


# ── maxcov: streamed selection == the paper's dense formulation ───────────────

def _dense_longest_and_shortest(candidates, color):
    """Algorithm 1 selection exactly as written (O(k^2) matrices), used as the reference."""
    if len(candidates) == 1:
        return [candidates[0]]
    means = np.array([np.mean([color[u] for u in c], axis=0) for c in candidates])
    dist = np.linalg.norm(means[:, None] - means[None], axis=-1)
    k = len(candidates)
    disjoint = np.array([[i != j and not (candidates[i] & candidates[j]) for j in range(k)] for i in range(k)])
    if not disjoint.any():
        return [candidates[0]]
    i, j = np.unravel_index(np.argmax(np.where(disjoint, dist, -1.0)), dist.shape)
    chosen, used, rest = [i, j], set(candidates[i]) | set(candidates[j]), [r for r in range(k) if r not in (i, j)]
    while rest:
        r = min(rest, key=lambda x: dist[chosen, x].min())
        rest.remove(r)
        if not (candidates[r] & used):
            chosen.append(r)
            used |= candidates[r]
    return [candidates[c] for c in chosen]


@pytest.mark.parametrize("seed", range(40))
def test_maxcov_streamed_selection_matches_dense(seed):
    r = np.random.default_rng(seed)
    n_units = int(r.integers(3, 25))
    cands = list({frozenset(r.choice(n_units, int(r.integers(1, 4)), replace=False).tolist())
                  for _ in range(int(r.integers(1, 60)))})
    color = {u: r.integers(0, 4, 3).astype(float) * 10 for u in range(n_units)}   # many ties
    assert maxcov._longest_and_shortest(cands, color) == _dense_longest_and_shortest(cands, color)


def test_maxcov_selection_memory_is_not_quadratic(monkeypatch):
    """20k candidates would need ~10 GB as dense (k, k, 3) float64; the stream needs blocks only."""
    k = 20_000
    cands = [frozenset([i]) for i in range(k)]
    color = {i: np.array([i % 97, i % 89, i % 83], float) for i in range(k)}
    monkeypatch.setattr(maxcov, "_distances_to", maxcov._distances_to)
    out = maxcov._longest_and_shortest(cands, color)
    assert len(out) == k                                   # all singletons are disjoint


# ── pooled threshold streaming ────────────────────────────────────────────────

def test_pooled_threshold_per_raster_streams_and_weighs_images_equally():
    big = np.concatenate([rng.normal(0.6, 0.05, 200_000), rng.normal(0.1, 0.05, 200_000)]).astype(np.float32)
    small = rng.normal(0.6, 0.05, 10_000).astype(np.float32)
    t_list = pooled_threshold([big, small], per_raster=5_000)
    t_gen = pooled_threshold((r for r in (big, small)), per_raster=5_000)
    assert t_list == t_gen
    assert 0.2 < t_list < 0.5
    assert pooled_threshold([big, small], per_raster=5_000, seed=1) == pytest.approx(t_list, abs=0.02)


# ── synthetic tags ────────────────────────────────────────────────────────────

def test_canopy_tag_changes_with_every_field():
    a = CanopySpec(seed=1)
    assert a.tag != CanopySpec(seed=1, chroma_sd=0.0).tag
    assert a.tag != CanopySpec(seed=1, illumination=0.0).tag           # not in the readable part
    assert a.tag == CanopySpec(seed=1).tag


# ── E0 analysis ───────────────────────────────────────────────────────────────

def _fake_e0(n_images=12, iou_follows_count=False):
    """5 configs per scene: n_segments falls with the config index. The true IoU either follows a
    random order of the configs (independent of n) or follows n itself. ev_lab tracks the IoU;
    weighted_variance tracks only the segment count."""
    rows = []
    for i in range(n_images):
        order = rng.permutation(5)
        for k, cfg in enumerate(["none", "a", "b", "c", "d"]):
            n = 100 - 20 * k + int(rng.integers(-3, 4))
            quality = n / 100 if iou_follows_count else order[k] / 4
            iou = 0.3 + 0.4 * quality + rng.normal(0, 0.005)
            if cfg == "d" and not iou_follows_count:
                iou += 0.5                                         # d is always the best
            rows.append({"image": f"s{i}", "config": cfg, "valley_depth": [0.0, 10.0][i % 2],
                         "brightness_sd": 0.0, "chroma_sd": 3.0, "seed": i // 2, "n_segments": n,
                         "gt_best_iou_mean": iou,
                         "ev_lab": iou + rng.normal(0, 0.002),
                         "weighted_variance": -n + rng.normal(0, 0.5)})
    return pd.DataFrame(rows)


def test_metric_validity_needs_information_beyond_the_count():
    v = e0.metric_validity(_fake_e0(), require_partial=True)
    assert bool(v.loc["ev_lab", "valid"]) is True and v.loc["ev_lab", "partial_rho_given_n"] > 0.5
    # IoU driven by the count, measure = a pure count proxy with the expected sign: it passes the
    # raw-correlation rule but not the partial one (it says nothing beyond the count)
    confounded = _fake_e0(iou_follows_count=True).assign(weighted_variance=lambda d: -d["n_segments"])
    loose = e0.metric_validity(confounded, require_partial=False)
    strict = e0.metric_validity(confounded, require_partial=True)
    assert loose.loc["weighted_variance", "mean_rho"] < -0.9 and bool(loose.loc["weighted_variance", "valid"])
    assert not bool(strict.loc["weighted_variance", "valid"])


def test_partial_spearman_removes_a_common_cause():
    z = rng.normal(size=200)
    x, y = z + 0.1 * rng.normal(size=200), z + 0.1 * rng.normal(size=200)
    assert abs(e0._partial_spearman(x, y, z)) < 0.25
    assert e0._partial_spearman(x, x + 0.01 * rng.normal(size=200), z) > 0.8


def test_retention_table_marks_methods_better_than_none():
    t = e0.retention_table(_fake_e0(), min_depth=6.0)
    assert set(t.index) == {"a", "b", "c", "d"}
    assert t.index[0] == "d" and bool(t.loc["d", "retained"])


def test_metric_validity_handles_too_few_rows():
    df = _fake_e0()
    out = e0.metric_validity(df[df["config"].isin(["none", "a"])])
    assert out.empty and "valid" in out.columns


# ── E3: ESP ───────────────────────────────────────────────────────────────────

def test_first_peak_and_esp_curve():
    assert e3.first_peak(np.arange(5.0), np.array([np.nan, 1.0, 3.0, 2.0, 4.0])) == 2.0
    assert e3.first_peak(np.arange(4.0), np.array([1.0, 2.0, 3.0, 4.0])) is None
    df = pd.DataFrame({"image": "a", "scene": "s", "split": "calibration",
                       "target_area": [500, 1000, 2000], "local_variance": [10.0, 11.0, 13.2]})
    curve = e3.esp_curve(df)
    assert np.isnan(curve["roc_lv"].iloc[0])
    assert curve["roc_lv"].iloc[1:].tolist() == pytest.approx([10.0, 20.0])


# ── common ────────────────────────────────────────────────────────────────────

def test_crop_window_stays_inside():
    win = common.crop_window((100, 50, 3), size=80)
    assert win[0] == slice(10, 90) and win[1] == slice(0, 50)


def test_e0_readers(tmp_path):
    assert common.e0_valid_metrics(e0_dir=tmp_path) is None
    pd.DataFrame({"metric": ["global_score", "ev_lab", "n_segments"],
                  "valid_fusion": [False, True, True], "valid_scale": [True, False, True],
                  "valid": [False, False, True]}).to_csv(tmp_path / "metric_validity.csv", index=False)
    assert common.e0_valid_metrics("scale", tmp_path) == ["global_score"]
    assert common.e0_valid_metrics("fusion", tmp_path) == ["ev_lab"]
    assert common.e0_valid_metrics("both", tmp_path) == []           # n_segments is never a criterion
    assert "global_score" in common.e0_note(tmp_path)


def test_mean_rank_uses_only_calibration_and_direction():
    df = pd.DataFrame({"image": ["a", "a", "b", "b", "c", "c"], "config": ["x", "y"] * 3,
                       "split": ["calibration"] * 4 + ["test"] * 2,
                       "good": [1, 2, 1, 2, 9, 0], "bad": [5, 1, 5, 1, 0, 9]})
    r = common.mean_rank(df, {"good": True, "bad": False})
    assert r.index[0] == "y" and r.loc["y", "mean_rank"] == 1.0


# ── registration cache ────────────────────────────────────────────────────────

def test_registration_is_cached_by_content(tmp_path, monkeypatch, scene):
    from tree_detection_cv.experiments import samples as samples_mod

    calls = []
    real = samples_mod.estimate_shift
    monkeypatch.setattr(samples_mod, "estimate_shift", lambda *a, **k: calls.append(1) or real(*a, **k))
    cache = StageCache(tmp_path)
    s = scene.as_sample("syn/reg")
    a = samples_mod.register_sample(s, cache=cache)
    n = len(calls)
    b = samples_mod.register_sample(s, cache=cache)
    assert n > 0 and len(calls) == n                                  # second call: no estimation
    assert a.shifts == b.shifts and [x[1] for x in a.registration] == [x[1] for x in b.registration]
    other = scene.as_sample("syn/reg")                                # same content, same key
    samples_mod.register_sample(other, cache=cache)
    assert len(calls) == n


def test_e1_amendment_excludes_degenerate_masks():
    from tree_detection_cv.experiments import e1_mask
    rows = []
    for img in ("a", "b"):
        for cfg, frac, cons in (("empty", 0.0, 0.0), ("full", 0.99, 0.70), ("good1", 0.7, 0.95),
                                ("good2", 0.72, 0.93), ("meh", 0.6, 0.80), ("ok", 0.65, 0.90)):
            rows.append({"image": img, "config": cfg, "split": "calibration",
                         "vegetation_fraction": frac, "consensus_iou": cons})
    assert set(e1_mask.eligible_configs(pd.DataFrame(rows))) == {"good1", "good2", "ok"}
