from enum import Enum


class SegmentationAlgorithm(str, Enum):
    WATERSHED = "watershed"
    SLIC = "slic"