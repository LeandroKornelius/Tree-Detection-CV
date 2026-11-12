"""Which OAM-TCD images the evaluation and the pipeline run on."""

from __future__ import annotations

from enum import Enum


class OamSample(str, Enum):
    GROUPS = "groups"  # images of groups.csv, grouped as natural / antropico
    TEST = "test"  # official test split of OAM-TCD (comparable to the literature)
    TRAIN = "train"  # train split without the images of the parameter searches

    def __str__(self) -> str:
        return self.value
