from enum import Enum


class FilterOptions(str, Enum):
    """Post-processing filters applied independently to the segmentation labels."""

    PROTOCOLS = "protocols"
    STARSHAPER = "starshaper"
