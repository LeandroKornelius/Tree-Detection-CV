"""
Tests of the superpixel-fusion package on small synthetic scenes (no dataset needed).

    pytest tests/test_fusion.py -q
"""

from __future__ import annotations

import numpy as np
from pydantic import ValidationError
import pytest
from scipy import ndimage as ndi

from tree_detection_cv.segmentation.fusion import merge_segments
from tree_detection_cv.segmentation.fusion._regions import mean_std, region_sums
from tree_detection_cv.types.fusion import (
    BoundaryParams,
    ConstrainedParams,
    FusionMethod,
    MaxCovParams,
    RagThresholdParams,
)

ALL_METHODS = [
    (FusionMethod.NONE, None),
    (FusionMethod.RAG_THRESHOLD, RagThresholdParams(color_threshold=10)),
    (FusionMethod.CONSTRAINED, ConstrainedParams(color_threshold=15, max_std_increase=None)),
    (FusionMethod.BOUNDARY, BoundaryParams()),
    (FusionMethod.MAXCOV, MaxCovParams(eps_max=20)),
]


# ── Synthetic scenes ──────────────────────────────────────────────────────────


def chain_scene():
    """Three pieces of one crown with gradual colour, on masked background."""
    rgb = np.zeros((40, 130, 3))
    labels = np.zeros((40, 130), dtype=np.int32)
    for k, (x0, col) in enumerate(
        [(0, (0.20, 0.50, 0.20)), (40, (0.22, 0.52, 0.21)), (80, (0.24, 0.54, 0.22))], 1
    ):
        labels[:, x0 + 5 : x0 + 45] = k
        rgb[:, x0 + 5 : x0 + 45] = col
    return rgb, labels


def shadow_scene():
    """Green crown, a very dark (shadow) superpixel and a second crown; background around."""
    rgb = np.zeros((100, 200, 3))
    labels = np.zeros((100, 200), dtype=np.int32)
    labels[20:80, 20:60], rgb[20:80, 20:60] = 1, (0.2, 0.5, 0.2)
    labels[20:80, 60:100], rgb[20:80, 60:100] = 2, (0.04, 0.05, 0.04)
    labels[20:80, 120:160], rgb[20:80, 120:160] = 3, (0.25, 0.55, 0.2)
    return rgb, labels


def two_crown_grid(seed=1):
    """6x6 grid of superpixels with shuffled labels: left half one colour, right half another."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(36) + 1
    labels = np.zeros((120, 120), dtype=np.int32)
    rgb = np.zeros((120, 120, 3))
    for i in range(6):
        for j in range(6):
            lbl = perm[i * 6 + j]
            labels[i * 20 : (i + 1) * 20, j * 20 : (j + 1) * 20] = lbl
            rgb[labels == lbl] = (0.2, (0.45 if j < 3 else 0.70) + rng.uniform(-0.01, 0.01), 0.2)
    return rgb, labels


# ── Invariants every method must keep ────────────────────────────────────────


@pytest.mark.parametrize("method,params", ALL_METHODS)
def test_background_stays_zero_and_labels_are_sequential(method, params):
    rgb, labels = shadow_scene()
    out = merge_segments(rgb, labels, method, params).labels
    assert (out[labels == 0] == 0).all()
    assert (out[labels > 0] > 0).all()
    present = np.unique(out[out > 0])
    assert present.tolist() == list(range(1, len(present) + 1))


@pytest.mark.parametrize("method,params", ALL_METHODS)
def test_output_is_a_coarsening_of_the_input(method, params):
    rgb, labels = two_crown_grid()
    out = merge_segments(rgb, labels, method, params).labels
    for lbl in np.unique(labels[labels > 0]):
        assert np.unique(out[labels == lbl]).size == 1  # no superpixel is ever split


@pytest.mark.parametrize("method,params", ALL_METHODS[1:4])
def test_independent_of_label_numbering(method, params):
    rgb, labels = two_crown_grid(seed=1)
    perm = np.concatenate([[0], np.random.default_rng(7).permutation(labels.max()) + 1])
    a = merge_segments(rgb, labels, method, params).labels
    b = merge_segments(rgb, perm[labels], method, params).labels
    pairs = {(x, y) for x, y in zip(a.ravel().tolist(), b.ravel().tolist())}
    assert len(pairs) == len(np.unique(a)) == len(np.unique(b))  # same partition


# ── Behaviour of each method ──────────────────────────────────────────────────


def test_none_returns_input_partition():
    rgb, labels = two_crown_grid()
    res = merge_segments(rgb, labels, FusionMethod.NONE)
    assert res.n_output == res.n_input == 36 and res.n_merges == 0


def test_constrained_merges_a_chain_in_one_pass():
    rgb, labels = chain_scene()
    res = merge_segments(
        rgb, labels, FusionMethod.CONSTRAINED, {"color_threshold": 15, "max_std_increase": None}
    )
    assert res.n_output == 1


def test_shadow_is_not_absorbed_by_background():
    rgb, labels = shadow_scene()
    for method, params in ALL_METHODS[1:]:
        out = merge_segments(rgb, labels, method, params).labels
        assert out[50, 80] > 0, method


@pytest.mark.parametrize("method,params", ALL_METHODS[1:])
def test_two_uniform_crowns_are_recovered(method, params):
    rgb, labels = two_crown_grid()
    res = merge_segments(rgb, labels, method, params)
    assert res.n_output == 2, method


def test_max_area_vetoes_merging():
    rgb, labels = two_crown_grid()
    res = merge_segments(
        rgb, labels, FusionMethod.CONSTRAINED, {"color_threshold": 15, "max_area": 800}
    )
    assert np.bincount(res.labels.ravel())[1:].max() <= 800


def test_boundary_keeps_crowns_separated_by_a_shadow_strip():
    rgb = np.zeros((60, 120, 3))
    labels = np.zeros((60, 120), dtype=np.int32)
    rgb[:, :] = (0.2, 0.5, 0.2)
    rgb[:, 56:64] = (0.06, 0.15, 0.06)  # dark strip between two identical crowns
    for k, x0 in enumerate(range(0, 120, 20), 1):
        labels[:, x0 : x0 + 20] = k
    res = merge_segments(
        rgb,
        labels,
        FusionMethod.BOUNDARY,
        BoundaryParams(valley_threshold=2.0, valley_sigma=2.0, color_threshold=40),
    )
    left, right = np.unique(res.labels[:, :50]), np.unique(res.labels[:, 70:])
    assert set(left).isdisjoint(right)


def test_maxcov_reports_truncation_info():
    rgb, labels = two_crown_grid()
    res = merge_segments(rgb, labels, FusionMethod.MAXCOV, MaxCovParams(eps_max=20))
    assert res.info["truncated_rounds"] == 0


def test_params_validation():
    rgb, labels = chain_scene()
    with pytest.raises(ValidationError):
        merge_segments(rgb, labels, FusionMethod.CONSTRAINED, {"not_a_param": 1})
    with pytest.raises(TypeError):
        merge_segments(rgb, labels, FusionMethod.CONSTRAINED, BoundaryParams())
    with pytest.raises(ValueError):
        merge_segments(rgb[..., :2], labels, FusionMethod.NONE)


# ── Helpers ───────────────────────────────────────────────────────────────────


def test_running_std_is_exact():
    rng = np.random.default_rng(0)
    px = np.vstack(
        [
            rng.normal((50, -20, 20), (3, 8, 2), (500, 3)),
            rng.normal((55, -10, 25), (3, 8, 2), (300, 3)),
        ]
    )
    features = px.reshape(800, 1, 3)
    labels = np.ones((800, 1), dtype=np.int32)
    n, s, s2 = region_sums(features, labels)
    assert mean_std(n[1], s[1], s2[1]) == pytest.approx(px.std(axis=0).mean(), rel=1e-9)
