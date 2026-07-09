import os
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

from .types.threshold_methods import ThresholdMethod

# Load environment variables from .env file if it exists
load_dotenv()

# Paths
PROJ_ROOT = Path(__file__).resolve().parents[1]
logger.info(f"PROJ_ROOT path is: {PROJ_ROOT}")

DATA_DIR = PROJ_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
INTERIM_DATA_DIR = DATA_DIR / "interim"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EXTERNAL_DATA_DIR = DATA_DIR / "external"

DATASET_DIR = RAW_DATA_DIR / "dataset_stratified"

REFERENCES_DIR = PROJ_ROOT / "references"
MANIFEST_PATH = REFERENCES_DIR / "dataset_manifest.csv"

MODELS_DIR = PROJ_ROOT / "models"

REPORTS_DIR = PROJ_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Dataset conventions (folder/file layout of dataset_stratified)
DATASET_SPLITS = ("train", "valid", "test")
DATASET_IMAGE_EXTENSIONS = (".jpg", ".tif")

# External resource (Default Dataset Option)
DATASET_GDRIVE_URL = os.getenv(
    "DATASET_GDRIVE_URL",
    "https://drive.google.com/file/d/1i5qx4BDk4CR87A_L594KrksNbbEnaYO2/view?usp=share_link",
)

# Segmentation pipeline defaults, chosen empirically during exploration
WATERSHED_NDVI_METHOD = ThresholdMethod.LI
WATERSHED_GRAY_THRESHOLD_METHOD = ThresholdMethod.MINIMUM
WATERSHED_MIN_DISTANCE = 100

SLIC_NDVI_METHOD = ThresholdMethod.OTSU
SLIC_N_SEGMENTS = 300
SLIC_COMPACTNESS = 10.0
SLIC_SIGMA = 0.5

logger.configure(extra={"image": ""})

try:
    from tqdm import tqdm

    logger.remove(0)
    logger.add(
        lambda msg: tqdm.write(msg, end=""),
        colorize=True,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - "
            "<level>{message}</level>{extra[image]}\n{exception}"
        ),
    )
except ModuleNotFoundError:
    pass
