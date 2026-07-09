from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict
from skimage.io import imread
import tifffile

from ..config import DATASET_DIR
from .image_types import ImageTypeEnum


class ImageRecord(BaseModel):
    """Metadata for a single image (or its label file) in the stratified dataset."""

    model_config = ConfigDict(use_enum_values=True)

    file_name: str
    file_type: Literal[".jpg", ".tif", ".txt"]
    file_split: Literal["test", "valid", "train"]
    file_image_type: ImageTypeEnum
    scene_type: str | None = None
    in_report_subset: bool = False
    notes: str | None = None

    def path(self) -> Path:
        return (
            DATASET_DIR
            / f"{self.file_image_type}"
            / self.file_split
            / "images"
            / f"{self.file_name}{self.file_type}"
        )

    def load(self) -> np.ndarray:
        """Loads the pixel data based on the file extension."""
        match self.file_type:
            case ".jpg":
                return imread(self.path())
            case ".tif":
                return tifffile.imread(self.path())
            case _:
                raise ValueError(f"Cannot load pixel data for file type '{self.file_type}'")
