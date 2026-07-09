"""
Downloads the UAV images from Google Drive and extracts them onto data/raw
"""

import zipfile

import gdown
from loguru import logger

from ..config import DATASET_GDRIVE_URL, RAW_DATA_DIR

ZIP_PATH = RAW_DATA_DIR / "dataset_stratified.zip"


def download_dataset() -> None:
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    if ZIP_PATH.exists():
        logger.info(f"Zip already exists at {ZIP_PATH}, skipping the download and extraction")
        return

    logger.info(f"Downloading dataset from Google Drive URL {DATASET_GDRIVE_URL}")
    try:
        gdown.download(DATASET_GDRIVE_URL, str(ZIP_PATH), quiet=False)
    except Exception as e:
        raise RuntimeError(f"Google Drive Dataset download failed: {e}") from e

    logger.info("Extracting zip files")
    try:
        with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
            zip_ref.extractall(RAW_DATA_DIR)
        logger.success(f"Dataset extracted at {RAW_DATA_DIR}")
    except Exception as e:
        raise RuntimeError(f"Zip file extraction failed: {e}") from e


if __name__ == "__main__":
    download_dataset()
