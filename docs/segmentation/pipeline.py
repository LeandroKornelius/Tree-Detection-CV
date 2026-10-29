"""
Definitive segmentation pipeline.

    vegetation mask (NDVI, NGRDI or VARI) -> segmentation (watershed and/or SLIC)
    -> area-protocol filtering

For every image processed, every intermediate artifact is saved under data/interim/{image_stem}/{algorithm}/
And the final crown-contour overlay for every AreaProtocol is saved under data/processed/{image_stem}/{algorithm}/ for future use.
"""

from __future__ import annotations

from pathlib import Path

from loguru import logger
import numpy as np
from tqdm import tqdm
import typer

from ..config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR, WATERSHED_MARKERS
from ..data.dataset import find_paired_record, get_dataset
from ..features.vegetation_index import RGB_INDEX_FUNCTIONS
from ..types.area_protocol import DEFAULT_AREA_PROTOCOLS, AreaProtocol
from ..types.image_record import ImageRecord
from ..types.image_types import ImageTypeEnum, strip_image_type_suffix
from ..types.segmentation_types import SegmentationAlgorithm
from ..types.vegetation_index import VegetationIndex
from ..types.watershed_markers import WatershedMarkers
from . import plots
from .filter_by_protocol import filter_by_protocols
from .slic import segment_slic
from .watershed import segment_watershed

app = typer.Typer()

PIPELINE_IMAGE_TYPE = ImageTypeEnum.RGB

DEFAULT_ALGORITHMS: tuple[SegmentationAlgorithm, ...] = (
    SegmentationAlgorithm.WATERSHED,
    SegmentationAlgorithm.SLIC,
)


def _load_rgb_ndvi(rgb_record: ImageRecord) -> tuple[np.ndarray, np.ndarray]:
    """Loads rgb_record's pixels plus its NDVI counterpart's, for the same scene."""
    rgb = rgb_record.load()
    ndvi_record = find_paired_record(rgb_record, ImageTypeEnum.NDVI)
    ndvi = ndvi_record.load()
    return rgb, ndvi


def _load_rgb_index(
    rgb_record: ImageRecord, index: VegetationIndex
) -> tuple[np.ndarray, np.ndarray]:
    """Loads rgb_record's pixels plus the `index` raster: the paired NDVI file, or computed from the RGB."""
    if index is VegetationIndex.NDVI:
        return _load_rgb_ndvi(rgb_record)
    rgb = rgb_record.load()
    return rgb, RGB_INDEX_FUNCTIONS[index](rgb)


def run_pipeline_for_image(
    record: ImageRecord,
    algorithms: tuple[SegmentationAlgorithm, ...] = DEFAULT_ALGORITHMS,
    protocols: tuple[AreaProtocol, ...] = DEFAULT_AREA_PROTOCOLS,
    interim_dir: Path = INTERIM_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    index: VegetationIndex = VegetationIndex.NDVI,
    markers: WatershedMarkers = WATERSHED_MARKERS,
) -> None:
    """
    Runs every requested algorithm for a single image, saving diagnostics and final overlays.
    Watershed outputs go to `watershed/` with the original DISTANCE markers and to
    `watershed_<markers>/` otherwise, so marker variants never overwrite each other.
    """
    rgb, vegetation = _load_rgb_index(record, index)
    image_stem = strip_image_type_suffix(record.file_name)

    with logger.contextualize(image=f" [image={record.file_name}]"):
        for algorithm in algorithms:
            folder = algorithm.value
            if (
                algorithm is SegmentationAlgorithm.WATERSHED
                and markers is not WatershedMarkers.DISTANCE
            ):
                folder = f"{algorithm.value}_{markers.value}"
            algo_interim_dir = interim_dir / image_stem / folder
            algo_processed_dir = processed_dir / image_stem / folder

            if algorithm is SegmentationAlgorithm.WATERSHED:
                result = segment_watershed(rgb, vegetation, index=index, markers=markers)
                labels = result.labels
                plots.save_watershed_diagnostics(rgb, result, algo_interim_dir)
            else:
                result = segment_slic(rgb, vegetation, index=index)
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
    index: VegetationIndex = typer.Option(
        VegetationIndex.NDVI,
        "--index",
        case_sensitive=False,
        help="Vegetation index used for the vegetation mask. NDVI uses the paired NDVI "
        "raster; NGRDI and VARI are computed from the RGB image.",
    ),
    markers: WatershedMarkers = typer.Option(
        WATERSHED_MARKERS,
        "--markers",
        case_sensitive=False,
        help="Watershed marker placement: distance (original), distance_solid or brightness.",
    ),
    interim_dir: Path = typer.Option(INTERIM_DATA_DIR, help="Root directory for diagnostic PNGs."),
    processed_dir: Path = typer.Option(
        PROCESSED_DATA_DIR, help="Root directory for final crown-contour overlays."
    ),
) -> None:
    records = list(get_dataset(image_type=PIPELINE_IMAGE_TYPE, manifest_only=manifest_only))
    logger.info(
        f"Running segmentation pipeline for {len(records)} image(s), "
        f"algorithms={[a.value for a in algorithms]}, index={index.value}, "
        f"markers={markers.value}, "
        f"manifest_only={manifest_only}"
    )

    n_failed = 0
    for record in tqdm(records):
        try:
            run_pipeline_for_image(
                record,
                algorithms=tuple(algorithms),
                interim_dir=interim_dir,
                processed_dir=processed_dir,
                index=index,
                markers=markers,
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
