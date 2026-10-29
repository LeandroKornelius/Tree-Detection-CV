import os
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger

from .types.mask_config import MaskConfig
from .types.slic_params import SlicInput, SlicParams
from .types.fusion import (
    BoundaryParams,
    ConstrainedParams,
    FusionMethod,
    MaxCovParams,
    PersistenceParams,
    RagThresholdParams,
)
from .types.threshold_methods import (
    LocalParams,
    MultiotsuParams,
    NiblackParams,
    SauvolaParams,
    ThresholdMethod,
)
from .types.vegetation_index import VegetationIndex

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
FUSION_REPORTS_DIR = REPORTS_DIR / "fusion"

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
WATERSHED_NDVI_METHOD = ThresholdMethod.LOCAL
WATERSHED_MIN_DISTANCE = 80

# Markers come from the distance transform of the solid crown shape (mask closed with a disk of
# this radius, holes up to this area filled, EDT smoothed with this sigma). All 0 = distance
# transform of the raw mask (original pipeline).
WATERSHED_MARKER_CLOSING_RADIUS = 7
WATERSHED_MARKER_MAX_HOLE_AREA = 5_000
WATERSHED_EDT_SIGMA = 3.0

SLIC_NDVI_METHOD = ThresholdMethod.OTSU
# LEGACY (segment_slic_legacy only): clips the Otsu threshold computed on the NDVI band after a
# 2nd-98th percentile stretch to [0, 1]. The clip has no NDVI unit; the current pipeline uses SLIC_MASK.
SLIC_NDVI_OTSU_CLIP_MIN = 0.20
SLIC_NDVI_OTSU_CLIP_MAX = 0.60
SLIC_N_SEGMENTS = 300
SLIC_COMPACTNESS = 10.0
SLIC_SIGMA = 0.5

# Current SLIC pipeline (segment_slic), set by experiments E1-E5 (reports/experiments/,
# references/experimentos: 2026-10-20). NDVI/NDRE are registered onto the RGB before use
# (data.registration): switching it off changes the result as much as a design choice (E5).
REGISTER_RASTERS = True
# E1: NDVI (most separable index), per-image Li threshold on the raw NDVI.
SLIC_MASK = MaskConfig(index=VegetationIndex.NDVI, method=ThresholdMethod.LI, clip=None,
                       min_object_size=500)
# E2: CIELAB with L* x 0.5. E3: target area 1000 px (Global Score rule; weak evidence, the GS is
# almost flat on the real images), compactness 10 (clear optimum of boundary adherence).
SLIC_PARAMS = SlicParams(input=SlicInput.LAB, lightness_weight=0.5, target_area=1_000,
                         compactness=10.0, sigma=0.5)

# Shared by both algorithms: drops NDVI-mask noise blobs at or below this pixel area.
NDVI_MASK_MIN_OBJECT_SIZE = 500

# Superpixel fusion after SLIC (tree_detection_cv.segmentation.fusion).
# PERSISTENCE is the method selected by E0 (synthetic canopies with known crowns: best IoU per
# crown, flat for h in [0.25, 1]) and checked on the real images in E4. The other methods keep
# their parameters for comparison: BOUNDARY and RAG_THRESHOLD at the best value of E0 (on the real
# images boundary chains crowns and rag barely merges), CONSTRAINED and MAXCOV at their earlier
# values (both rejected in E0).
FUSION_METHOD = FusionMethod.PERSISTENCE
FUSION_PARAMS = {
    FusionMethod.RAG_THRESHOLD: RagThresholdParams(color_threshold=3.0),
    FusionMethod.CONSTRAINED: ConstrainedParams(
        color_threshold=10.0,
        lightness_weight=0.5,
        max_std=None,
        max_std_increase=3.0,
        max_area=250_000,
    ),
    FusionMethod.BOUNDARY: BoundaryParams(
        valley_threshold=0.5,
        valley_sigma=3.0,
        color_threshold=25.0,
        lightness_weight=0.5,
        max_std_increase=None,
        max_area=250_000,
    ),
    FusionMethod.MAXCOV: MaxCovParams(eps_max=40.0, eps_step=1.0, max_layer_size=20_000),
    FusionMethod.PERSISTENCE: PersistenceParams(persistence=0.25, valley_sigma=3.0),
}

# Area protocols (min, max) in pixels for 1000 x 1000 tiles, as in the TCC1 report (Table 3.1).
AREA_PROTOCOLS = {
    "P1": (1_000, 30_000),
    "P2": (2_000, 80_000),
    "P3": (1_500, 150_000),
    "P4": (3_500, 50_000),
}
REFERENCE_PROTOCOL = "P2"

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
