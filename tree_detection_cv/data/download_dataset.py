"""
Downloads the UAV images from Google Drive and extracts them onto data/raw
"""

import zipfile
import gdown
from loguru import logger
from pathlib import Path

from ..config import DATASET_GDRIVE_URL, RAW_DATA_DIR


def download_dataset_from_drive(zip_path: Path) -> None:
    logger.info(f"Downloading dataset from Google Drive URL {DATASET_GDRIVE_URL}")
    try:
        gdown.download(url=DATASET_GDRIVE_URL, output=str(zip_path), quiet=False)
    except Exception as e:
        raise RuntimeError(f"Google Drive Dataset download failed: {e}") from e


def extract_zip_files(zip_path: Path) -> None:
    logger.info(f"Extracting zip files from {zip_path}")
    try:
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(RAW_DATA_DIR)
        logger.success(f"Dataset extracted at {RAW_DATA_DIR}")
    except Exception as e:
        raise RuntimeError(f"Zip file extraction failed: {e}") from e


def download_and_extract_dataset(dataset_download_output: str = "dataset_stratified.zip") -> None:
    zip_path = RAW_DATA_DIR / f"{dataset_download_output}"
    extraction_marker = RAW_DATA_DIR / f".{Path(dataset_download_output).stem}_extracted"

    # Creates the raw directory and its parents directorys if not existent. Doesn't raise error if directorys exist
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Download the ZIP if it doesn't exist
    if not zip_path.exists(): 
        logger.info(f"Downloading dataset from Google Drive URL {DATASET_GDRIVE_URL}")
        download_dataset_from_drive(zip_path)
    # Skip the download if the ZIP already exists
    else:
        logger.info(f"Zip already exists at {zip_path}, skipping the dataset zip download from Google Drive")

    # Extract the ZIP if it hasn't already been extracted
    if not extraction_marker.exists():
        extract_zip_files(zip_path)
        extraction_marker.touch()
    else:
        logger.info(f"Dataset already extracted at {RAW_DATA_DIR}, skipping extraction")


if __name__ == "__main__":
    download_and_extract_dataset()
