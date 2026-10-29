from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SuperpixelResult:
    """Output of segmentation.superpixels.run_slic."""

    labels: np.ndarray
    """int32 label image: 0 = outside the vegetation mask, 1..n_effective = superpixels."""

    n_requested: int
    n_effective: int
    elapsed_s: float

    skimage_compactness: float
    """Value actually passed to skimage (compactness / input amplitude inside the mask)."""

    n_filled: int = 0
    """Vegetation patches skimage left unlabelled (no seed fell in them), each made one superpixel."""

    filled_pixels: int = 0

    def info(self) -> dict:
        return {"n_requested": self.n_requested, "n_effective": self.n_effective,
                "elapsed_s": self.elapsed_s, "skimage_compactness": self.skimage_compactness,
                "n_filled": self.n_filled, "filled_pixels": self.filled_pixels}
