"""
Calibration / test split.

Parameters are chosen ONLY on the calibration images (one per scene by default); every reported
number comes from the remaining test images. The split is a deterministic function of the sample
ids and the seed, so it is the same in every experiment and on every machine.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
import hashlib

from .samples import Sample

CALIBRATION, TEST = "calibration", "test"


def _rank(seed: int, sample_id: str) -> str:
    return hashlib.sha1(f"{seed}:{sample_id}".encode()).hexdigest()


def assign_split(samples: Iterable[Sample], n_calibration_per_scene: int = 1, seed: int = 0) -> dict[str, str]:
    """sample id -> "calibration" | "test"; `n_calibration_per_scene` per scene type."""
    by_scene: dict[str | None, list[str]] = defaultdict(list)
    for s in samples:
        by_scene[s.scene_type].append(s.id)
    split = {}
    for ids in by_scene.values():
        ordered = sorted(ids, key=lambda i: _rank(seed, i))
        for k, sample_id in enumerate(ordered):
            split[sample_id] = CALIBRATION if k < n_calibration_per_scene else TEST
    return split
