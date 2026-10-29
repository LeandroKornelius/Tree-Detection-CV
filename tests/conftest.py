from pathlib import Path
import sys

import pytest

from tree_detection_cv.experiments.synthetic import make_scene


sys.path.insert(0, str(Path(__file__).parent))  # tests/fake_dataset.py


@pytest.fixture(scope="session")
def scene():
    return make_scene(size=256, n_crowns=8, shadow=0.35, seed=1)


@pytest.fixture(scope="session")
def sample(scene):
    return scene.as_sample("synthetic/s1", "mata_densa")
