"""
Vegetation indices that can drive the vegetation mask.
"""

from enum import Enum


class VegetationIndex(str, Enum):
    NDVI = "NDVI"
    NDRE = "NDRE"
    NGRDI = "NGRDI"
    VARI = "VARI"
    EXG = "ExG"

    @property
    def is_rgb_only(self) -> bool:
        """True when the index is computed from the RGB image, with no paired multispectral raster."""
        return self not in (VegetationIndex.NDVI, VegetationIndex.NDRE)
