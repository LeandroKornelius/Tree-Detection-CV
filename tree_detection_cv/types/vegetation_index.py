"""
Vegetation indices that can drive the vegetation mask.
"""

from enum import Enum


class VegetationIndex(str, Enum):
    NDVI = "NDVI"
    NGRDI = "NGRDI"
    VARI = "VARI"
    EXG = "ExG"

    @property
    def is_rgb_only(self) -> bool:
        """True when the index is computed from the RGB image, with no paired NIR raster."""
        return self is not VegetationIndex.NDVI
