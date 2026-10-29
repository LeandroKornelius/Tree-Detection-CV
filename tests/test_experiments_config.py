import numpy as np
from pydantic import ValidationError
import pytest

from tree_detection_cv.experiments.cache import StageCache
from tree_detection_cv.experiments.config import (FusionConfig, MaskConfig, fusion_key, mask_key,
                                                  superpixels_key)
from tree_detection_cv.types.fusion import FusionMethod
from tree_detection_cv.types.slic_params import SlicInput, SlicParams
from tree_detection_cv.types.threshold_methods import ThresholdMethod
from tree_detection_cv.types.vegetation_index import VegetationIndex


def test_keys_are_stable_and_parameter_sensitive():
    a = mask_key("scene", MaskConfig())
    assert a == mask_key("scene", MaskConfig())
    assert a != mask_key("scene", MaskConfig(method=ThresholdMethod.LI))
    assert a != mask_key("other", MaskConfig())


def test_changing_a_stage_invalidates_only_what_follows():
    m1, m2 = mask_key("x", MaskConfig()), mask_key("x", MaskConfig(closing_radius=3))
    s = SlicParams()
    assert superpixels_key(m1, s) != superpixels_key(m2, s)
    f1 = FusionConfig(method=FusionMethod.RAG_THRESHOLD, params={"color_threshold": 10.0})
    f2 = FusionConfig(method=FusionMethod.RAG_THRESHOLD, params={"color_threshold": 12.0})
    sk = superpixels_key(m1, s)
    assert fusion_key(sk, f1) == fusion_key(sk, f1) != fusion_key(sk, f2)


def test_fusion_params_are_validated_up_front():
    with pytest.raises(ValidationError):
        FusionConfig(method=FusionMethod.BOUNDARY, params={"valley_sigmaa": 3.0})


@pytest.mark.parametrize("kw", [
    dict(kind="crown", index=VegetationIndex.EXG),   # T = 0 is a physical NDVI cut
    dict(crown_window=150),
    dict(unknown=1),
])
def test_mask_config_rejects_invalid(kw):
    with pytest.raises(ValidationError):
        MaskConfig(**kw)


def test_slic_params_reject_invalid():
    with pytest.raises(ValidationError):
        SlicParams(input="rgb_raw")
    with pytest.raises(ValidationError):
        SlicParams(target_area=None, n_segments=None)
    assert SlicParams(input="lab_ndvi").input.required_index == "NDVI"
    assert SlicInput.HSV_CIRCULAR.required_index is None


def test_cache_computes_once(tmp_path):
    cache, calls = StageCache(tmp_path), []

    def compute():
        calls.append(1)
        return {"x": np.arange(5)}, {"ok": True}

    a1, _ = cache.get("stage", "k", compute)
    a2, i2 = cache.get("stage", "k", compute)
    assert len(calls) == 1 and i2 == {"ok": True}
    np.testing.assert_array_equal(a1["x"], a2["x"])


def test_disabled_cache_always_computes():
    cache, calls = StageCache(None), []
    compute = lambda: (calls.append(1) or {"x": np.zeros(1)}, {})
    cache.get("s", "k", compute)
    cache.get("s", "k", compute)
    assert len(calls) == 2


def test_cache_tolerates_a_locked_target(tmp_path, monkeypatch):
    """Windows: os.replace raises PermissionError while another worker reads the same key."""
    import os as _os
    from tree_detection_cv.experiments import cache as cache_mod

    cache = StageCache(tmp_path)
    cache.get("s", "k", lambda: ({"a": np.ones(3)}, {"v": 1}))      # target now exists
    real = _os.replace

    def locked(src, dst):
        raise PermissionError("Acesso negado")
    monkeypatch.setattr(cache_mod.os, "replace", locked)
    cache._publish(str(tmp_path / "tmp.npz"), cache._path("s", "k"))   # no exception
    monkeypatch.setattr(cache_mod.os, "replace", real)
    arrays, info = cache.get("s", "k", lambda: (_ for _ in ()).throw(AssertionError))
    assert info == {"v": 1} and arrays["a"].sum() == 3
    leftovers = [p for p in (tmp_path / "s").iterdir() if p.name != "k.npz"]
    assert leftovers == []


def test_cache_recomputes_a_corrupt_record(tmp_path):
    cache = StageCache(tmp_path)
    p = cache._path("s", "k")
    p.parent.mkdir(parents=True)
    p.write_bytes(b"not a zip")
    arrays, info = cache.get("s", "k", lambda: ({"a": np.zeros(2)}, {"v": 2}))
    assert info == {"v": 2} and cache.get("s", "k", lambda: 1 / 0)[1] == {"v": 2}
