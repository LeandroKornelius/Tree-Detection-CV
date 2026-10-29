"""
Dataset parser.

Builds an iterator of ImageRecord for the tree-crown segmentation pipeline,
either for every image of a given type found on disk or restricted to the
images listed in the manifest. Shared code between the Watershed and SLIC
segmentation pipelines.
"""

from pathlib import Path
from typing import Iterator

from loguru import logger
import pandas as pd

from ..config import DATASET_DIR, DATASET_IMAGE_EXTENSIONS, DATASET_SPLITS, MANIFEST_PATH
from ..types.image_record import ImageRecord
from ..types.image_types import (
    IMAGE_TYPE_FILENAME_SUFFIX,
    MANIFEST_FILENAME_SUFFIX,
    ImageTypeEnum,
    strip_image_type_suffix,
)


def load_manifest(manifest_path: Path = MANIFEST_PATH) -> pd.DataFrame:
    return pd.read_csv(manifest_path)


def _find_image_path(
    file_name: str, image_type: ImageTypeEnum, dataset_dir: Path
) -> tuple[Path, str] | None:
    """
    Searches every split for the manifest entry file_name under image_type
    returns (path, split) or None.
    """
    base_name = file_name.removesuffix(MANIFEST_FILENAME_SUFFIX)
    target_name = base_name + IMAGE_TYPE_FILENAME_SUFFIX[image_type]
    for split in DATASET_SPLITS:
        images_dir = dataset_dir / image_type.value / split / "images"
        for extension in DATASET_IMAGE_EXTENSIONS:
            candidate = images_dir / f"{target_name}{extension}"
            if candidate.exists():
                return candidate, split
    return None


def find_paired_record(
    record: ImageRecord, image_type: ImageTypeEnum, dataset_dir: Path = DATASET_DIR
) -> ImageRecord:
    """
    Resolves the counterpart of record for a different image_type
    Example: 
    Going from an RGB record to its NDVI counterpart for the same image
    """
    base_name = strip_image_type_suffix(record.file_name)
    target_name = base_name + IMAGE_TYPE_FILENAME_SUFFIX[image_type]
    images_dir = dataset_dir / image_type.value / record.file_split / "images"
    for extension in DATASET_IMAGE_EXTENSIONS:
        candidate = images_dir / f"{target_name}{extension}"
        if candidate.exists():
            return ImageRecord(
                file_name=candidate.stem,
                file_type=candidate.suffix,
                file_split=record.file_split,
                file_image_type=image_type,
            )
    raise FileNotFoundError(
        f"No '{image_type.value}' counterpart found for '{record.file_name}' "
        f"(split={record.file_split})"
    )


def iter_all_images(
    image_type: ImageTypeEnum, dataset_dir: Path = DATASET_DIR, include_augmented: bool = False
) -> Iterator[ImageRecord]:
    """
    Yields an ImageRecord for every image of image_type found on disk, across all splits.
    """
    for split in DATASET_SPLITS:
        images_dir = dataset_dir / image_type.value / split / "images"

        if not images_dir.is_dir():
            continue

        for extension in DATASET_IMAGE_EXTENSIONS:
            for image_path in sorted(images_dir.glob(f"*{extension}")):
                if not include_augmented and "_aug" in image_path.stem:
                    continue
                yield ImageRecord(
                    file_name=image_path.stem,
                    file_type=image_path.suffix,
                    file_split=split,
                    file_image_type=image_type,
                )


def _optional_str(value) -> str | None:
    """Empty manifest cells come back from pandas as NaN, which ImageRecord rejects as a string."""
    return None if pd.isna(value) else str(value)


def iter_manifest_images(
    image_type: ImageTypeEnum,
    manifest_path: Path = MANIFEST_PATH,
    dataset_dir: Path = DATASET_DIR,
) -> Iterator[ImageRecord]:
    """Yields an ImageRecord for every image listed in the manifest, resolved on disk for image_type."""
    manifest = load_manifest(manifest_path)
    for row in manifest.itertuples(index=False):
        found = _find_image_path(row.filename, image_type, dataset_dir)
        if found is None:
            logger.warning(
                f"Manifest entry '{row.filename}' not found on disk for image type "
                f"'{image_type.value}'; skipping."
            )
            continue

        image_path, split = found
        yield ImageRecord(
            file_name=image_path.stem,
            file_type=image_path.suffix,
            file_split=split,
            file_image_type=image_type,
            scene_type=_optional_str(row.scene_type),
            in_report_subset=row.in_report_subset,
            notes=_optional_str(row.notes),
        )


def get_dataset(
    image_type: ImageTypeEnum = ImageTypeEnum.RGB,
    manifest_only: bool = True,
    dataset_dir: Path = DATASET_DIR,
    manifest_path: Path = MANIFEST_PATH,
    include_augmented: bool = False,
) -> Iterator[ImageRecord]:
    """
    Iterator of ImageRecord for the requested image type.
    """
    if manifest_only:
        return iter_manifest_images(
            image_type, manifest_path=manifest_path, dataset_dir=dataset_dir
        )
    return iter_all_images(
        image_type, dataset_dir=dataset_dir, include_augmented=include_augmented
    )
