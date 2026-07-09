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
    Recovers the shared scene id from an on-disk stem, regardless of which image type produced it
    """
    for suffix in sorted(IMAGE_TYPE_FILENAME_SUFFIX.values(), key=len, reverse=True):
        if file_name.endswith(suffix):
            return file_name[: -len(suffix)]
    return file_name
