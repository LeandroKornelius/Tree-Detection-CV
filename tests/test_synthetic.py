import numpy as np
import pytest

from tree_detection_cv.experiments.synthetic import CanopySpec, make_canopy, realized_valley


@pytest.fixture(scope="module")
def canopy():
    return make_canopy(CanopySpec(size=256, seed=3))


def test_crowns_touch_without_overlap(canopy):
    gt = canopy.gt
    k = gt.max()
    assert k >= 8
    touching = ((gt[:, :-1] != gt[:, 1:]) & (gt[:, :-1] > 0) & (gt[:, 1:] > 0)).sum()
    assert touching > 50                                  # dense canopy: shared crown borders
    assert 0.5 < (gt > 0).mean() < 0.95


def test_deterministic_per_spec():
    a, b = make_canopy(CanopySpec(size=128, seed=1)), make_canopy(CanopySpec(size=128, seed=1))
    np.testing.assert_array_equal(a.rgb, b.rgb)
    np.testing.assert_array_equal(a.gt, b.gt)
    assert not np.array_equal(a.rgb, make_canopy(CanopySpec(size=128, seed=2)).rgb)


def test_valley_depth_is_what_a_method_can_see():
    depths = [realized_valley(make_canopy(CanopySpec(size=256, valley_depth=d, texture=3, illumination=3,
                                                     seed=0))) for d in (0, 5, 10, 20)]
    assert depths[0] < 1.5                                 # no valley -> ~0
    assert all(b > a for a, b in zip(depths, depths[1:]))  # monotonic in the control
    assert depths[-1] > 8


def test_ndvi_mask_matches_crowns(canopy):
    assert ((canopy.ndvi > 0.45) == (canopy.gt > 0)).mean() > 0.99


def test_brightness_steps_between_crowns():
    flat = make_canopy(CanopySpec(size=256, brightness_sd=0, seed=0))
    steps = make_canopy(CanopySpec(size=256, brightness_sd=8, seed=0))
    from skimage.color import rgb2lab
    def crown_means(s):
        L = rgb2lab(s.rgb / 255)[..., 0]
        return np.array([L[s.gt == k].mean() for k in range(1, s.gt.max() + 1) if (s.gt == k).any()])
    assert crown_means(steps).std() > 2 * crown_means(flat).std()
