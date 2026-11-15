import os
from pathlib import Path
from dotenv import load_dotenv
from loguru import logger

from .types.large_criterion import LargeCriterion
from .types.pipeline_dataset import PipelineDataset
from .types.segmentation_profile import (
    CrownFilterProfile,
    SegmentationProfile,
    SlicProfile,
    WatershedProfile,
)
from .types.vegetation_index import VegetationIndex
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

# Vegetation mask, shared by the Watershed and SLIC pipelines.
# NORMALIZE rescales the vegetation index raster to [0, 1] via a 2nd-98th percentile stretch
# before thresholding. THRESHOLD_CLIP clips the computed threshold to this range (in those
# normalized units, so it requires NORMALIZE), guarding against degenerate histograms;
# None disables it.
VEGETATION_MASK_NORMALIZE = True
VEGETATION_MASK_THRESHOLD_CLIP: tuple[float, float] | None = (0.20, 0.60)

# Segmentation pipeline defaults, chosen empirically during exploration
WATERSHED_THRESHOLD_METHOD = ThresholdMethod.MINIMUM
WATERSHED_MIN_DISTANCE = 80
# Grayscale mask: the grayscale of the vegetation pixels is thresholded with this (global) method
# and intersected with the vegetation mask, separating the bright crowns from the darker
# vegetation between them. Enabled only for the Cerrado profile (better crown contours there)
WATERSHED_GRAY_THRESHOLD_METHOD = ThresholdMethod.MINIMUM

SLIC_THRESHOLD_METHOD = ThresholdMethod.OTSU
SLIC_N_SEGMENTS = 300
SLIC_COMPACTNESS = 10.0
SLIC_SIGMA = 0.5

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
EXTERNAL_GSD_M = 0.10               # NEON and OAM-TCD, confirmed in the rasters' metadata
EVAL_MAX_SLIC_SEGMENTS = 6000       # upper bound of n_segments after rescaling
EVAL_IOU_THRESHOLDS = (0.4, 0.5)
EVAL_COVERAGE_FRAC = 0.5            # share of an object inside another for it to count as covered
EVAL_CANOPY_IGNORE_FRAC = 0.5       # OAM-TCD: predictions above this share in canopy are ignored
EVAL_CROWN_FILTER_CRITERION = LargeCriterion.CV_AND_ADHERENCE

# Evaluation protocol on the external datasets (evaluation/evaluate_neon.py, evaluate_oam.py)
NEON_EVAL_RGB_DIR = EXTERNAL_DATA_DIR / "neontree" / "evaluation" / "evaluation" / "RGB"
NEON_ANNOTATIONS_CSV = NEON_EVAL_RGB_DIR / "benchmark_annotations.csv"  # image-annotated crowns
OAM_TCD_DIR = EXTERNAL_DATA_DIR / "oam_tcd"
OAM_TCD_GROUPS_CSV = PROJ_ROOT / "groups.csv"
OAM_TCD_SEARCH_CSV = OAM_TCD_DIR / "selection_mask_search.csv"  # images of the parameter searches
OAM_TCD_EVAL_SPLIT = "test"
EVAL_IOU_THRESHOLD = 0.4            # minimum IoU of a valid GT-prediction pair
EVAL_SWEEP_IOU_THRESHOLDS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)

# Field-delineated NEON crowns (OSBS, MLBS) of the NeonTreeEvaluation R package
NEON_CROWNS_URL = (
    "https://raw.githubusercontent.com/weecology/NeonTreeEvaluation_package/"
    "master/data/crown_polygons.rda"
)
NEON_CROWNS_DIR = EXTERNAL_DATA_DIR / "neontree" / "field_crowns"

# Segmentation profile of each dataset (pipeline.py --dataset, evaluate_external.py).
# CERRADO keeps the defaults above. NEON and OAM-TCD use the best configuration of the parameter
# searches (notebooks/watershed and notebooks/slic, *_parameters_evaluation), at 10 cm:
#   NEON     Watershed: best recall of 50 images.  SLIC: best recall of 10 images.
#   OAM-TCD  mask: best pooled pixel IoU of 50 images (same mask for both algorithms).
#            Watershed: min_distance = 80 rescaled to 10 cm, not searched.
#            SLIC: best recall of the tree instances of 10 images.
# `crown_filter` (minimum-area cut followed by the starshaper). CERRADO has no reference
# annotations: min_area, k_small and min_segments were chosen visually on two images of each
# scene type, in a grid of min_area (100, 500, 2500 px) x k_small (3, 1, 0.5), in
# notebooks/filter/cerrado_filter_parameters.ipynb; min_segments is lower than the default
# because the 1000 x 1000 px images keep fewer than 20 segments outside the border after the
# cut. On NEON and OAM-TCD the search looked for the highest per-image mean F1 of the
# Watershed (IoU >= 0.4) in a grid of min_area x k_small, run with the profile's
# segmentation on the 194 NEON images and on 40 stratified OAM-TCD test tiles; k_large and the
# criterion made no difference to the F1 and keep the defaults:
#   NEON     min_area 300-1000 px, k_small 0.5-3: F1 0.138 -> 0.206 (k_small has no effect there)
#   OAM-TCD  min_area 25-400 px, k_small 0.5-3:   F1 0.095 -> 0.130
DATASET_PROFILES: dict[PipelineDataset, SegmentationProfile] = {
    PipelineDataset.CERRADO: SegmentationProfile(
        index=VegetationIndex.NDVI,
        gsd_m=PROJECT_GSD_M,
        watershed=WatershedProfile(
            threshold_method=WATERSHED_THRESHOLD_METHOD,
            min_distance=WATERSHED_MIN_DISTANCE,
            gray_threshold_method=WATERSHED_GRAY_THRESHOLD_METHOD,
        ),
        slic=SlicProfile(
            threshold_method=SLIC_THRESHOLD_METHOD,
            n_segments=SLIC_N_SEGMENTS,
            compactness=SLIC_COMPACTNESS,
            sigma=SLIC_SIGMA,
        ),
        crown_filter=CrownFilterProfile(
            min_area=100,
            k_small=0.5,
            k_large=CROWN_FILTER_K_LARGE,
            criterion=CROWN_FILTER_LARGE_CRITERION,
            min_segments=10,
        ),
    ),
    PipelineDataset.NEON: SegmentationProfile(
        index=VegetationIndex.EXG,
        gsd_m=EXTERNAL_GSD_M,
        watershed=WatershedProfile(threshold_method=ThresholdMethod.LOCAL, min_distance=30),
        slic=SlicProfile(
            threshold_method=ThresholdMethod.MINIMUM, n_segments=100, compactness=60.0, sigma=0.0
        ),
        crown_filter=CrownFilterProfile(
            min_area=100,
            k_small=0.5,
            k_large=CROWN_FILTER_K_LARGE,
            criterion=CROWN_FILTER_LARGE_CRITERION,
            min_segments=CROWN_FILTER_MIN_SEGMENTS,
        ),
    ),
    PipelineDataset.OAM_TCD: SegmentationProfile(
        index=VegetationIndex.EXG,
        gsd_m=EXTERNAL_GSD_M,
        watershed=WatershedProfile(threshold_method=ThresholdMethod.OTSU, min_distance=80),
        slic=SlicProfile(
            threshold_method=ThresholdMethod.LI, n_segments=500, compactness=30.0, sigma=0.0
        ),
        crown_filter=CrownFilterProfile(
            min_area=50,
            k_small=1.0,
            k_large=CROWN_FILTER_K_LARGE,
            criterion=CROWN_FILTER_LARGE_CRITERION,
            min_segments=CROWN_FILTER_MIN_SEGMENTS,
        ),
    ),
}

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
