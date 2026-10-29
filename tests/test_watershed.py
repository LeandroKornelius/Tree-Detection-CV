"""Watershed markers from the solid crown shape, on synthetic scenes (NDVI 0.8 / 0.1, Otsu)."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.segmentation import watershed as skimage_watershed

from tree_detection_cv.segmentation.watershed import segment_watershed, solid_mask
from tree_detection_cv.types.threshold_methods import ThresholdMethod

YY, XX = np.mgrid[:300, :300]
ORIGINAL = {"marker_closing_radius": 0, "marker_max_hole_area": 0, "edt_sigma": 0}


def disc(cy, cx, r):
    return (YY - cy) ** 2 + (XX - cx) ** 2 < r**2


def lace(mask, seed=0):
    """Keeps ~60% of the mask in small blobs, like a mask that only catches bright foliage."""
    noise = ndi.gaussian_filter(np.random.default_rng(seed).normal(size=mask.shape), 2)
    return mask & (noise > np.quantile(noise[mask], 0.4))


def run(mask, **kw):
    gray = np.where(mask, 0.6, 0.1)
    rgb = np.repeat(gray[..., None], 3, axis=-1).astype(np.float32)
    ndvi = np.where(mask, 0.8, 0.1).astype(np.float32)
    return segment_watershed(rgb, ndvi, ndvi_method=ThresholdMethod.OTSU, **kw)


def test_all_zero_settings_reproduce_the_original_pipeline():
    result = run(lace(disc(150, 150, 80)), min_distance=20, **ORIGINAL)
    mask = result.ndvi_mask
    distance = ndi.distance_transform_edt(mask)
    coords = peak_local_max(distance, footprint=np.ones((3, 3)), labels=mask, min_distance=20)
    seeds = np.zeros(mask.shape, bool)
    seeds[tuple(coords.T)] = True
    expected = skimage_watershed(result.surface, ndi.label(seeds)[0], mask=mask)
    np.testing.assert_array_equal(result.labels, expected)
    np.testing.assert_array_equal(result.marker_mask, mask)


def test_lace_crown_gets_fewer_markers_with_the_solid_mask():
    mask = lace(disc(150, 150, 80))
    original = run(mask, min_distance=20, **ORIGINAL)
    solid = run(mask, min_distance=20)
    assert original.n_segments > 1
    assert solid.n_segments == 1


def test_separate_crowns_stay_separate():
    two = disc(150, 80, 50) | disc(150, 220, 50)  # 40 px gap
    assert run(lace(two), min_distance=20).n_segments == 2


def test_labels_stay_on_the_mask_and_are_sequential():
    result = run(lace(disc(150, 100, 60) | disc(150, 200, 50)), min_distance=20)
    assert not result.labels[~result.ndvi_mask].any()
    ids = np.unique(result.labels[result.labels > 0])
    np.testing.assert_array_equal(ids, np.arange(1, len(ids) + 1))
    assert result.n_segments == len(ids) <= result.n_markers


def test_solid_mask_fills_lace_and_never_removes_pixels():
    crowns = disc(150, 80, 50) | disc(150, 220, 50)
    laced = lace(crowns)
    solid = solid_mask(laced, closing_radius=7, max_hole_area=5_000)
    assert solid[laced].all()
    assert solid[crowns].mean() > 0.97
    assert not solid[150, 150]
    np.testing.assert_array_equal(solid_mask(laced, 0, 0), laced)
