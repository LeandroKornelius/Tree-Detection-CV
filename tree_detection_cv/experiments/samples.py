"""
A `Sample` is one scene the experiments run on: an id, a scene type, picklable loaders and the
registration shifts of its paired rasters.

Experiments depend on this small interface instead of `data.dataset`, so they run the same on the
manifest (`samples_from_dataset`) and on synthetic scenes held in memory (`Sample.from_arrays`).
Loaders are module-level functions bound with functools.partial (no lambdas), so a Sample can be
sent to joblib worker processes.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from functools import partial
import hashlib
from pathlib import Path

import numpy as np

from ..data.registration import Shift, apply_shift, estimate_shift
from ..features.ndvi_mask import ensure_ndvi_float32
from ..features.vegetation_index import compute_vegetation_index
from ..segmentation.superpixels import to_unit_rgb
from ..types.vegetation_index import VegetationIndex
from .cache import StageCache
from .config import short_hash

RASTER_INDICES = (VegetationIndex.NDVI, VegetationIndex.NDRE)


@dataclass(frozen=True)
class Sample:
    id: str
    """Unique and stable scene id (strip_image_type_suffix of the RGB file name)."""

    scene_type: str | None
    load_rgb: Callable[[], np.ndarray] = field(repr=False, compare=False)
    """Raw RGB as stored (uint8 from the JPG)."""

    load_raster: Callable[[VegetationIndex], np.ndarray | None] = field(repr=False, compare=False)
    """Raw paired raster (NDVI/NDRE, drone encoding) or None when missing. Never shifted."""

    shifts: tuple[tuple[str, float, float], ...] = ()
    """(index value, dy, dx) applied to each paired raster; empty = no registration."""

    registration: tuple[tuple[str, Shift], ...] = field(default=(), repr=False, compare=False)
    """Full registration record per raster (candidates, scores), for reports."""

    load_reference: Callable[[], np.ndarray] | None = field(default=None, repr=False, compare=False)
    """Reference crown labels (0 = background) when they exist: synthetic scenes only, for now."""

    @property
    def cache_id(self) -> str:
        """Goes into every cache key: the registration shifts are part of the input data."""
        if not self.shifts:
            return self.id
        tag = ";".join(f"{n}:{dy:+.2f},{dx:+.2f}" for n, dy, dx in self.shifts)
        return f"{self.id}@{tag}"

    def shift_of(self, index: VegetationIndex) -> tuple[float, float]:
        for name, dy, dx in self.shifts:
            if name == index.value:
                return dy, dx
        return 0.0, 0.0

    def rgb_unit(self) -> np.ndarray:
        return to_unit_rgb(self.load_rgb())

    def physical_raster(self, index: VegetationIndex) -> np.ndarray:
        """Paired raster in index units, registered onto the RGB when a shift is set."""
        raw = self.load_raster(index)
        if raw is None:
            raise FileNotFoundError(f"{self.id}: no {index.value} raster")
        return apply_shift(np.squeeze(ensure_ndvi_float32(raw)), self.shift_of(index))

    def vegetation_index(self, index: VegetationIndex, rgb: np.ndarray | None = None) -> np.ndarray:
        rgb = self.load_rgb() if rgb is None else rgb
        if index.is_rgb_only:
            return compute_vegetation_index(index, rgb)
        return compute_vegetation_index(index, rgb, **{index.value.lower(): self.physical_raster(index)})

    @classmethod
    def from_arrays(cls, id: str, rgb: np.ndarray, rasters: dict[VegetationIndex, np.ndarray],
                    scene_type: str | None = None, reference: np.ndarray | None = None) -> "Sample":
        return cls(id, scene_type, partial(_constant, rgb), partial(_lookup, dict(rasters)),
                   load_reference=None if reference is None else partial(_constant, reference))


def _constant(value):
    return value


def _lookup(table: dict, key):
    return table.get(key)


REGISTRATION_VERSION = 1


def _content_hash(*arrays: np.ndarray) -> str:
    h = hashlib.sha1()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype}{a.shape}".encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()[:16]


def _shift_to_json(s: Shift) -> dict:
    return {"dy": s.dy, "dx": s.dx, "chosen_by": s.chosen_by, "gain": s.gain,
            "candidates": {k: list(v) for k, v in s.candidates.items()}}


def _shift_from_json(d: dict) -> Shift:
    return Shift(d["dy"], d["dx"], d["chosen_by"], d["gain"],
                 {k: tuple(v) for k, v in d["candidates"].items()})


def register_sample(sample: Sample, max_shift: float = 30.0, min_gain: float = 0.0,
                    cache: StageCache | None = None) -> Sample:
    """
    Copy of `sample` with every available paired raster registered onto its RGB.

    With `cache`, the estimated shifts are stored under a key made of the CONTENT of the RGB and of
    the rasters (plus the parameters), so a re-exported raster is registered again and an
    unchanged one is not.
    """
    rgb = sample.load_rgb()
    rasters = {i: r for i in RASTER_INDICES if (r := sample.load_raster(i)) is not None}

    def compute():
        recs = {i.value: _shift_to_json(estimate_shift(rgb, np.squeeze(ensure_ndvi_float32(r)),
                                                       max_shift, min_gain))
                for i, r in rasters.items()}
        return {}, {"records": recs}

    if cache is not None and rasters:
        key = short_hash("registration", REGISTRATION_VERSION, _content_hash(rgb, *rasters.values()),
                         max_shift, min_gain)
        _, info = cache.get("registration", key, compute)
    else:
        _, info = compute()
    records = [(name, _shift_from_json(d)) for name, d in info["records"].items()]
    shifts = [(name, round(s.dy, 2), round(s.dx, 2)) for name, s in records if not s.is_identity]
    return replace(sample, shifts=tuple(shifts), registration=tuple(records))


# ── dataset ───────────────────────────────────────────────────────────────────

def _record_path(record, dataset_dir: Path) -> Path:
    image_type = str(getattr(record.file_image_type, "value", record.file_image_type))
    return dataset_dir / image_type / record.file_split / "images" / f"{record.file_name}{record.file_type}"


def _load_record(record, dataset_dir: Path) -> np.ndarray:
    """Same readers as ImageRecord.load, but under `dataset_dir` (ImageRecord.path() always uses
    config.DATASET_DIR)."""
    import tifffile
    from skimage.io import imread

    path = _record_path(record, dataset_dir)
    return tifffile.imread(path) if record.file_type == ".tif" else imread(path)


def _load_paired(record, dataset_dir: Path, index: VegetationIndex) -> np.ndarray | None:
    from ..data.dataset import find_paired_record
    from ..types.image_types import ImageTypeEnum

    image_type = {VegetationIndex.NDVI: ImageTypeEnum.NDVI, VegetationIndex.NDRE: ImageTypeEnum.NDRE}[index]
    try:
        paired = find_paired_record(record, image_type, dataset_dir=dataset_dir)
    except FileNotFoundError:
        return None
    return _load_record(paired, dataset_dir)


def samples_from_dataset(manifest_only: bool = True, dataset_dir=None, manifest_path=None,
                         register: bool = True, max_shift: float = 30.0,
                         cache: StageCache | None = None) -> Iterator[Sample]:
    """One Sample per RGB record of the stratified dataset (defaults: config paths).
    With `register`, NDVI/NDRE are aligned onto the RGB (data.registration); `cache` keeps the
    estimated shifts between runs."""
    from ..config import DATASET_DIR, MANIFEST_PATH
    from ..data.dataset import get_dataset
    from ..types.image_types import ImageTypeEnum, strip_image_type_suffix

    dataset_dir = Path(DATASET_DIR if dataset_dir is None else dataset_dir)
    manifest_path = MANIFEST_PATH if manifest_path is None else manifest_path
    for record in get_dataset(ImageTypeEnum.RGB, manifest_only=manifest_only,
                              dataset_dir=dataset_dir, manifest_path=manifest_path):
        sample = Sample(strip_image_type_suffix(record.file_name), record.scene_type,
                        partial(_load_record, record, dataset_dir),
                        partial(_load_paired, record, dataset_dir))
        yield register_sample(sample, max_shift, cache=cache) if register else sample
