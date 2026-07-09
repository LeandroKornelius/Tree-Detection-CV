"""
Definitive segmentation pipeline.

    NDVI mask -> segmentation (watershed and/or SLIC) -> area-protocol filtering

For every image processed, every intermediate artifact is saved under
`data/interim/{image_stem}/{algorithm}/` (diagnostic PNGs, annotated with the
threshold method/value that produced each one) and the final crown-contour
overlay for every `AreaProtocol` is saved under
`data/processed/{image_stem}/{algorithm}/` for later reuse.

    uv run python -m tree_detection_cv.segmentation.pipeline
    uv run python -m tree_detection_cv.segmentation.pipeline --no-manifest-only
    uv run python -m tree_detection_cv.segmentation.pipeline --algorithm watershed
"""

from __future__ import annotations

from pathlib import Path

from loguru import logger
import numpy as np
from tqdm import tqdm
import typer

from ..config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR
from ..data.dataset import find_paired_record, get_dataset
from ..types.area_protocol import DEFAULT_AREA_PROTOCOLS, AreaProtocol
from ..types.image_record import ImageRecord
from ..types.image_types import ImageTypeEnum, strip_image_type_suffix
from ..types.segmentation_types import SegmentationAlgorithm
from . import plots
from .filter_by_protocol import filter_by_protocols
from .slic import segment_slic
from .watershed import segment_watershed

app = typer.Typer()

# The manifest's join key follows the RGB naming convention, so RGB is used
# to enumerate scenes; its NDVI counterpart is then resolved per scene via
# `find_paired_record`. (The `fused-ndvi` raster also bundles an "RGB" triplet
# alongside its NDVI band, but that triplet is a false-color composite, not
# true visible RGB, so it can't stand in for the real `rgb/` files here.)
PIPELINE_IMAGE_TYPE = ImageTypeEnum.RGB

DEFAULT_ALGORITHMS: tuple[SegmentationAlgorithm, ...] = (
    SegmentationAlgorithm.WATERSHED,
    SegmentationAlgorithm.SLIC,
)


def _load_rgb_ndvi(rgb_record: ImageRecord) -> tuple[np.ndarray, np.ndarray]:
    """Loads `rgb_record`'s pixels plus its NDVI counterpart's, for the same scene."""
    rgb = rgb_record.load()
    ndvi_record = find_paired_record(rgb_record, ImageTypeEnum.NDVI)
    ndvi = ndvi_record.load()
    return rgb, ndvi


def run_pipeline_for_image(
    record: ImageRecord,
    algorithms: tuple[SegmentationAlgorithm, ...] = DEFAULT_ALGORITHMS,
    protocols: tuple[AreaProtocol, ...] = DEFAULT_AREA_PROTOCOLS,
    interim_dir: Path = INTERIM_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
) -> None:
    """Runs every requested algorithm for a single image, saving diagnostics and final overlays."""
    rgb, ndvi = _load_rgb_ndvi(record)
    image_stem = strip_image_type_suffix(record.file_name)

    for algorithm in algorithms:
        algo_interim_dir = interim_dir / image_stem / algorithm.value
        algo_processed_dir = processed_dir / image_stem / algorithm.value

        if algorithm is SegmentationAlgorithm.WATERSHED:
            result = segment_watershed(rgb, ndvi)
            labels = result.labels
            plots.save_watershed_diagnostics(rgb, result, algo_interim_dir)
        else:
            result = segment_slic(rgb, ndvi)
            labels = result.labels
            plots.save_slic_diagnostics(rgb, result, algo_interim_dir)

        by_protocol = filter_by_protocols(labels, protocols)
        for protocol in protocols:
            filtered = by_protocol[protocol.name]
            out_path = algo_processed_dir / f"{protocol.name}_{protocol.description}.png"
            plots.save_contour_overlay(rgb, filtered, out_path)


@app.command()
def main(
    manifest_only: bool = typer.Option(
        True,
        help="Restrict to the images listed in the manifest (default) or process every "
        "image found on disk.",
    ),
    algorithms: list[SegmentationAlgorithm] = typer.Option(
        list(DEFAULT_ALGORITHMS),
        "--algorithm",
        help="Segmentation algorithm(s) to run; repeat the flag to select more than one. "
        "Defaults to running both.",
    ),
    interim_dir: Path = typer.Option(INTERIM_DATA_DIR, help="Root directory for diagnostic PNGs."),
    processed_dir: Path = typer.Option(
        PROCESSED_DATA_DIR, help="Root directory for final crown-contour overlays."
    ),
) -> None:
    records = list(get_dataset(image_type=PIPELINE_IMAGE_TYPE, manifest_only=manifest_only))
    logger.info(
        f"Running segmentation pipeline for {len(records)} image(s), "
        f"algorithms={[a.value for a in algorithms]}, manifest_only={manifest_only}"
    )

    n_failed = 0
    for record in tqdm(records):
        try:
            run_pipeline_for_image(
                record,
                algorithms=tuple(algorithms),
                interim_dir=interim_dir,
                processed_dir=processed_dir,
            )
        except Exception:
            n_failed += 1
            logger.exception(f"Pipeline failed for '{record.file_name}'; skipping.")

    if n_failed:
        logger.warning(
            f"Segmentation pipeline complete with {n_failed}/{len(records)} failure(s)."
        )
    else:
        logger.success(f"Segmentation pipeline complete for {len(records)} image(s).")


if __name__ == "__main__":
    app()
