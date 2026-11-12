"""Datasets the pipeline can run on; each has its own segmentation profile in config.py."""

from __future__ import annotations

from enum import Enum


class PipelineDataset(str, Enum):
    CERRADO = "cerrado"  # project imagery in data/raw (RGB + NDVI), config.py defaults
    NEON = "neon"  # NeonTreeEvaluation, 10 cm RGB
    OAM_TCD = "oam_tcd"  # OAM-TCD, 10 cm RGB

    def __str__(self) -> str:
        return self.value
