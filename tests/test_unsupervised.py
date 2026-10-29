import numpy as np
import pandas as pd
import pytest

from tree_detection_cv.evaluation.unsupervised import (boundary_contrast, explained_variation,
                                                       global_score, mask_iou, mask_metrics,
                                                       morans_i, segmentation_metrics,
                                                       variation_of_information,
                                                       weighted_variance)

rng = np.random.default_rng(0)
IMG = rng.normal(size=(40, 40, 3))


def test_explained_variation_bounds():
    every_pixel = np.arange(1, 1601).reshape(40, 40)
    one = np.ones((40, 40), int)
    assert explained_variation(IMG, every_pixel) == pytest.approx(1.0)
    assert explained_variation(IMG, one) == pytest.approx(0.0, abs=1e-12)


def test_explained_variation_of_a_perfect_partition():
    img = np.zeros((40, 40, 1))
    img[:, 20:] = 10
    labels = np.where(np.arange(40)[None, :] < 20, 1, 2) * np.ones((40, 1), int)
    assert explained_variation(img, labels) == pytest.approx(1.0)


def test_background_is_ignored():
    labels = np.ones((40, 40), int)
    labels[:, :10] = 0
    img = IMG.copy()
    img[:, :10] = 1e6                                       # huge values outside the mask
    assert weighted_variance(img, labels) == pytest.approx(IMG[:, 10:].reshape(-1, 3).var(0).mean())


def test_weighted_variance_rises_and_morans_i_falls_with_merging():
    img = np.repeat(np.linspace(0, 10, 8), 5)[None, :, None] * np.ones((40, 1, 1)) + 0.1 * rng.normal(size=(40, 40, 1))
    fine = (np.arange(40) // 5 + 1)[None, :] * np.ones((40, 1), int)        # 8 strips
    coarse = (np.arange(40) // 20 + 1)[None, :] * np.ones((40, 1), int)     # 2 halves
    assert weighted_variance(img, coarse) > weighted_variance(img, fine)
    assert morans_i(img, fine) > 0.5                          # gradient: neighbours alike
    checker = ((np.arange(8)[:, None] + np.arange(8)[None, :]) % 2).repeat(5, 0).repeat(5, 1)[..., None] * 10.0
    blocks = (np.arange(8)[:, None] * 8 + np.arange(8)[None, :] + 1).repeat(5, 0).repeat(5, 1)
    assert morans_i(checker, blocks) < -0.5                   # neighbours opposite


def test_global_score_normalises_within_image():
    t = pd.DataFrame({"image": ["a", "a", "b", "b"], "weighted_variance": [1, 3, 10, 30],
                      "morans_i": [0.9, 0.1, 0.5, 0.2]})
    gs = global_score(t)
    assert list(gs) == [1.0, 1.0, 1.0, 1.0]
    t["morans_i"] = [0.9, 0.1, 0.9, 0.1]
    t["weighted_variance"] = [1, 1.1, 1, 1.1]
    assert list(global_score(t)) == [1.0, 1.0, 1.0, 1.0]


def test_boundary_contrast_rewards_boundaries_on_edges():
    L = np.where(np.arange(60)[None, :] < 30, 30.0, 60.0) * np.ones((60, 1)) + rng.normal(0, 0.5, (60, 60))
    on_edge = np.where(np.arange(60)[None, :] < 30, 1, 2) * np.ones((60, 1), int)
    off_edge = np.where(np.arange(60)[:, None] < 30, 1, 2) * np.ones((1, 60), int)
    assert boundary_contrast(L, on_edge) > 5
    assert boundary_contrast(L, off_edge) < 2


def test_variation_of_information():
    a = np.repeat(np.arange(1, 5), 25).reshape(10, 10)
    assert variation_of_information(a, a)["vi"] == pytest.approx(0.0, abs=1e-12)
    relabelled = 10 - a
    assert variation_of_information(a, relabelled)["vi"] == pytest.approx(0.0, abs=1e-12)
    one = np.ones_like(a)
    v = variation_of_information(a, one)
    assert v["vi"] == pytest.approx(2.0)                    # H(A) = log2(4)
    assert v == variation_of_information(one, a)            # symmetric
    assert 0 < v["nvi"] <= 1


def test_mask_metrics():
    m = np.zeros((100, 100), bool)
    m[10:40, 10:40] = True
    m[20:25, 20:25] = False                                 # one hole
    m[60:90, 60:90] = True
    r = mask_metrics(m)
    assert r["components_per_mpx"] == pytest.approx(2 / 0.01)
    assert r["holes_per_mpx"] == pytest.approx(1 / 0.01)
    assert mask_iou(m, m) == 1.0 and mask_iou(m, ~m) == 0.0


def test_segmentation_metrics_on_synthetic(scene):
    from tree_detection_cv.segmentation.slic import segment_slic
    r = segment_slic(scene.rgb, scene.encode_uint8(scene.ndvi), register=False)
    m = segmentation_metrics(r.masked_rgb, r.labels, ndvi=scene.ndvi)
    assert m["n_segments"] == r.n_segments
    assert 0 < m["ev_lab"] < 1 and 0 < m["ev_ndvi"] < 1
    assert m["boundary_contrast"] > 1                       # SLIC boundaries follow edges
    assert 0 < m["solidity_weighted"] <= 1


def test_mean_segment_std():
    from tree_detection_cv.evaluation.unsupervised import mean_segment_std
    img = np.zeros((10, 20, 1))
    img[:, 10:] = rng.normal(0, 2.0, (10, 10, 1))
    labels = np.where(np.arange(20)[None, :] < 10, 1, 2) * np.ones((10, 1), int)
    assert mean_segment_std(img, labels) == pytest.approx(img[:, 10:].std() / 2, rel=1e-6)
