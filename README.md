# Tree-Detection-CV

<a target="_blank" href="https://cookiecutter-data-science.drivendata.org/">
    <img src="https://img.shields.io/badge/CCDS-Project%20template-328F97?logo=cookiecutter" />
</a>

This repository contains the code developed for our undergraduate thesis. The application delineates individual tree crowns and identifies invasive species in UAV imagery of the Cerrado biome, supporting ecological monitoring and conservation efforts through automated analysis.

## How it works

Tree crowns are delineated with a classical image-processing pipeline (no training required):

```
NDVI mask -> segmentation (Watershed and/or SLIC) -> area-protocol filtering
```

1. **NDVI mask** ([`features/ndvi_mask.py`](tree_detection_cv/features/ndvi_mask.py)) — thresholds the NDVI raster (Otsu, minimum, or another method from [`types/threshold_methods.py`](tree_detection_cv/types/threshold_methods.py)) into a binary vegetation mask, discarding small noise blobs.
2. **Segmentation** — two algorithms turn the vegetation mask into candidate tree-crown regions:
   - **Watershed** ([`segmentation/watershed.py`](tree_detection_cv/segmentation/watershed.py)): grayscale image restricted to vegetation → binarized → distance transform → local-maxima markers → watershed.
   - **SLIC** ([`segmentation/slic.py`](tree_detection_cv/segmentation/slic.py)): RGB image restricted to vegetation → SLIC superpixels.
3. **Area-protocol filtering** ([`segmentation/filter_by_protocol.py`](tree_detection_cv/segmentation/filter_by_protocol.py)) — keeps only segments whose pixel area falls inside one of several named bounds (`P1`–`P4`, from conservative to liberal), defined in [`types/area_protocol.py`](tree_detection_cv/types/area_protocol.py).

Both algorithms and the filtering protocols are orchestrated end to end by [`segmentation/pipeline.py`](tree_detection_cv/segmentation/pipeline.py).

## Getting started

### Requirements

- Python >= 3.11
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

### Installation

```bash
uv sync
```

### Dataset

The UAV image dataset is not tracked in git. Download and extract it with:

```bash
uv run python -m tree_detection_cv.data.download_dataset
```

This fetches `dataset_stratified.zip` from Google Drive and unpacks it into `data/raw/`. The source URL can be overridden by setting `DATASET_GDRIVE_URL` in a `.env` file at the project root. The dataset is organized by image type (`rgb`, `ndvi`, `ndre`, fused variants, ...) and split (`train`/`valid`/`test`); [`references/dataset_manifest.csv`](references/dataset_manifest.csv) lists the curated subset of scenes (with `scene_type` and notes) used for the thesis report.

### Running the segmentation pipeline

```bash
uv run python -m tree_detection_cv.segmentation.pipeline # process only the images contained on the manifest
```

Useful options:

```bash
uv run python -m tree_detection_cv.segmentation.pipeline --help
uv run python -m tree_detection_cv.segmentation.pipeline --algorithm watershed # runs only the watershed pipeline
uv run python -m tree_detection_cv.segmentation.pipeline --algorithm slic # runs only the slic pipeline
uv run python -m tree_detection_cv.segmentation.pipeline --no-manifest-only   # process every image on disk, not just the manifest
```

For each processed image, the pipeline writes:

- `data/interim/{image_stem}/{algorithm}/` — intermediate diagnostics (masks, markers, distance maps, etc.).
- `data/processed/{image_stem}/{algorithm}/` — final crown-contour overlays, one PNG per area protocol.

### Notebooks

[`notebooks/`](notebooks/) contains the exploratory work used to arrive at the pipeline's defaults (threshold methods, SLIC parameters, watershed marker distance, etc.), including `slic_all_tests.ipynb` and `watershed_all_tests.ipynb`.

## Project organization

```
├── data
│   ├── external           <- Data from third-party sources.
│   ├── interim             <- Intermediate segmentation diagnostics, per image/algorithm.
│   ├── processed           <- Final crown-contour overlays, per image/algorithm/protocol.
│   └── raw                 <- The UAV dataset (downloaded, not tracked in git).
├── notebooks                <- Exploratory notebooks used to tune the pipelines.
├── references
│   └── dataset_manifest.csv <- Curated list of scenes used for the thesis report.
├── reports/figures          <- Generated figures for the written report.
├── tree_detection_cv         <- Source code.
│   ├── config.py             <- Paths and pipeline default parameters.
│   ├── data/                 <- Dataset download and iteration (dataset.py, download_dataset.py).
│   ├── features/             <- NDVI vegetation masking, shared by both algorithms.
│   ├── segmentation/         <- Watershed, SLIC, area-protocol filtering, plots, and the pipeline entrypoint.
│   └── types/                <- Pydantic models and enums shared across the codebase.
└── pyproject.toml            <- Project metadata and dependencies.
```

--------
