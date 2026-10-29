import os
from pathlib import Path
from dotenv import load_dotenv
from loguru import logger

from .types.large_criterion import LargeCriterion
from .types.threshold_methods import (
    ThresholdMethod,
    LocalParams,
    MultiotsuParams,
    NiblackParams,
    SauvolaParams,
)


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

# External datasets
ZENODO_RECORD = "5914554"
BENCHMARK_FILES = ("annotations.zip", "evaluation.zip", "training.zip")

# Threshold Defaults, chosen empirically during exploration
THRESHOLD_LOCAL = LocalParams(block_size=601, method="gaussian", offset=0.0)
THRESHOLD_NIBLACK = NiblackParams(window_size=25, k=0.2)
THRESHOLD_SAUVOLA = SauvolaParams(window_size=25, k=0.2, r=None)
THRESHOLD_MULTIOTSU = MultiotsuParams(classes=3, nbins=256)

# Segmentation pipeline defaults, chosen empirically during exploration
WATERSHED_THRESHOLD_METHOD = ThresholdMethod.LOCAL
WATERSHED_MIN_DISTANCE = 80

SLIC_THRESHOLD_METHOD = ThresholdMethod.OTSU
# Clips the threshold (computed on the vegetation index raster after a 2nd-98th
# percentile stretch to [0, 1]) to this range, guarding against degenerate histograms.
SLIC_THRESHOLD_CLIP_MIN = 0.20
SLIC_THRESHOLD_CLIP_MAX = 0.60
SLIC_N_SEGMENTS = 300
SLIC_COMPACTNESS = 10.0
SLIC_SIGMA = 0.5

# Shared by both algorithms: drops vegetation-mask noise blobs at or below this pixel area.
VEGETATION_MASK_MIN_OBJECT_SIZE = 500

# StarShaper Filter
CROWN_FILTER_N_RAYS = 32            # number of rays
CROWN_FILTER_RAY_STEP = 0.5         # Δ, pixels
CROWN_FILTER_MAD_SCALE = 1.4826     # c
CROWN_FILTER_K_SMALL = 3.0
CROWN_FILTER_K_LARGE = 3.0
CROWN_FILTER_MIN_SEGMENTS = 20      # minimum of segments, images below this will not be filtered
CROWN_FILTER_CENTER_TIE_TOL = 0.5   # px below the EDT maximum still counted as a centre candidate
CROWN_FILTER_LARGE_CRITERION = LargeCriterion.CV  # area > T_size AND cv > T_cv (plan, step 9)

# Project imagery scale, used to rescale the pixel parameters above to other datasets.
# The GSD is NOT recorded in the images: it is ESTIMATED from the median YOLO crown box side
# (205 px) and the median crown size of the OAM-TCD Cerrado tiles (~4.2 m box side).
PROJECT_GSD_M = 0.02
PROJECT_IMAGE_SIDE_PX = 1000

# Full-pipeline evaluation on the external datasets (evaluation/evaluate_external.py)
EXTERNAL_EVAL_DIR = REPORTS_DIR / "pipeline_eval"

# Split of LARGE_CANDIDATE segments, as fractions of the image's typical crown radius
CROWN_SPLIT_MIN_PROMINENCE_FRAC = 0.3  # h of the EDT h-maxima
CROWN_SPLIT_MIN_PEAK_FRAC = 0.5        # minimum EDT value of a peak to become a marker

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
