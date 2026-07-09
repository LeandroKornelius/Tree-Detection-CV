from enum import Enum


class ImageTypeEnum(str, Enum):
    FUSED = "fused"
    FUSED_NDRE = "fused-ndre"
    FUSED_NDVI = "fused-ndvi"
    NDRE = "ndre"
    NDVI = "ndvi"
    RGB = "rgb"
    RGB_NDRE = "rgb-ndre"
    RGB_NDVI = "rgb-ndvi"


# Every image type names the same underlying scene differently on disk (e.g.
# scene "processed-DJI_20240828142257_0136" is "..._D.JPG" under rgb/ but
# "..._FUSED_NDVI.TIF" under fused-ndvi/). The dataset manifest's `filename`
# column always uses the RGB convention (ends in "_D"), so resolving a
# manifest entry against any other image type requires remapping that suffix
# first (see `data.dataset._find_image_path`).
IMAGE_TYPE_FILENAME_SUFFIX: dict[ImageTypeEnum, str] = {
    ImageTypeEnum.RGB: "_D",
    ImageTypeEnum.NDVI: "_NDVI",
    ImageTypeEnum.NDRE: "_NDRE",
    ImageTypeEnum.FUSED: "_D_FUSED",
    ImageTypeEnum.FUSED_NDRE: "_FUSED_NDRE",
    ImageTypeEnum.FUSED_NDVI: "_FUSED_NDVI",
    ImageTypeEnum.RGB_NDRE: "_RGB_NDRE",
    ImageTypeEnum.RGB_NDVI: "_RGB_NDVI",
}

MANIFEST_FILENAME_SUFFIX = IMAGE_TYPE_FILENAME_SUFFIX[ImageTypeEnum.RGB]


def strip_image_type_suffix(file_name: str) -> str:
    """
    Recovers the shared scene id from an on-disk stem, regardless of which
    image type produced it (e.g. both "processed-..._D" and
    "processed..._FUSED_NDVI" strip down to "processed-...").

    Longest suffix first: "_FUSED_NDVI" also ends with "_NDVI", so checking
    short suffixes first would under-strip it.
    """
    for suffix in sorted(IMAGE_TYPE_FILENAME_SUFFIX.values(), key=len, reverse=True):
        if file_name.endswith(suffix):
            return file_name[: -len(suffix)]
    return file_name
