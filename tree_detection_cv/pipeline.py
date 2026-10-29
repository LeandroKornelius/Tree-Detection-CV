"""
Definitive segmentation pipeline.

    vegetation mask (NDVI, NGRDI or VARI) -> segmentation (watershed and/or SLIC)
    -> post-processing: area protocols and/or starshaper (crown filter: SMALL removed,
       LARGE_CANDIDATE split), each applied independently to the same segmentation

For every image processed, every intermediate artifact is saved under data/interim/{image_stem}/{algorithm}/
And the final crown-contour overlay for every selected filter (one per AreaProtocol, one for the
starshaper) is saved under data/processed/{image_stem}/{algorithm}/ for future use.
"""

from __future__ import annotations

from pathlib import Path

from loguru import logger
import numpy as np
from tqdm import tqdm
import typer

from .config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR
from .data.dataset import find_paired_record, get_dataset
from .features.vegetation_index import RGB_INDEX_FUNCTIONS
from .postprocessing.area_filter import filter_by_protocols
from .postprocessing.crown_filter import apply_classes, run_crown_filter
from .postprocessing.split import split_large_segments
from .segmentation.slic import segment_slic
from .segmentation.watershed import segment_watershed
from .types.area_protocol import DEFAULT_AREA_PROTOCOLS, AreaProtocol
from .types.filter_types import FilterOptions
from .types.image_record import ImageRecord
from .types.image_types import ImageTypeEnum, strip_image_type_suffix
from .types.segment_class import SegmentClass
from .types.segmentation_types import SegmentationAlgorithm
from .types.vegetation_index import VegetationIndex
from .visualization import plots

app = typer.Typer()

PIPELINE_IMAGE_TYPE = ImageTypeEnum.RGB

DEFAULT_ALGORITHMS: tuple[SegmentationAlgorithm, ...] = (
    SegmentationAlgorithm.WATERSHED,
    SegmentationAlgorithm.SLIC,
)

DEFAULT_FILTERS: tuple[FilterOptions, ...] = (FilterOptions.STARSHAPER,)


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


def _apply_protocol_filter(
    rgb: np.ndarray,
    labels: np.ndarray,
    protocols: tuple[AreaProtocol, ...],
    processed_dir: Path,
) -> None:
    """Filters the segments by every area protocol and saves one contour overlay per protocol (processed)."""
    by_protocol = filter_by_protocols(labels, protocols)
    for protocol in protocols:
        filtered = by_protocol[protocol.name]
        out_path = processed_dir / f"{protocol.name}_{protocol.description}.png"
        plots.save_contour_overlay(rgb, filtered, out_path)


def _apply_crown_filter(
    rgb: np.ndarray,
    labels: np.ndarray,
    surface: np.ndarray | None,
    interim_dir: Path,
    processed_dir: Path,
) -> None:
    """
    Classifies the segments, splits the LARGE_CANDIDATE ones and removes the SMALL ones.
    Saves the class table and class overlay (interim) and the final contours (processed).
    """
    crown = run_crown_filter(labels)
    counts = crown.counts()
    logger.info(f"Crown filter classes: {counts.to_dict()}")

    interim_dir.mkdir(parents=True, exist_ok=True)
    crown.table.to_csv(interim_dir / "crown_filter_table.csv")
    plots.save_crown_filter_classes(rgb, labels, crown.table, interim_dir / "crown_filter_classes.png")

    # Split first: new parts get fresh ids (absent from the table), SMALL ids are untouched
    split_labels, _ = split_large_segments(labels, crown, surface=surface)
    final_labels = apply_classes(split_labels, crown.table, remove=(SegmentClass.SMALL,))
    plots.save_labels_contour_overlay(rgb, final_labels, processed_dir / "crown_filter.png")


def run_pipeline_for_image(
    record: ImageRecord,
    algorithms: tuple[SegmentationAlgorithm, ...] = DEFAULT_ALGORITHMS,
    protocols: tuple[AreaProtocol, ...] = DEFAULT_AREA_PROTOCOLS,
    interim_dir: Path = INTERIM_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    index: VegetationIndex = VegetationIndex.NDVI,
    filters: tuple[FilterOptions, ...] = DEFAULT_FILTERS,
) -> None:
    """
    Runs every requested algorithm for a single image, saving interim diagnostics and final overlays.
    Each selected filter is applied independently to the same segmentation labels.
    """
    if not filters:
        logger.warning("No post-processing filter selected; only the segmentation will be saved.")

    rgb, vegetation = _load_rgb_index(record, index)
    image_stem = strip_image_type_suffix(record.file_name)

    with logger.contextualize(image=f" [image={record.file_name}]"):
        for algorithm in algorithms:

            # Interim and Processed images locations
            algo_interim_dir = interim_dir / image_stem / algorithm.value
            algo_processed_dir = processed_dir / image_stem / algorithm.value

            # Segmentation 
            if algorithm is SegmentationAlgorithm.WATERSHED:
                result = segment_watershed(rgb, vegetation, index=index)
                labels = result.labels
                surface = result.surface
                plots.save_watershed_diagnostics(rgb, result, algo_interim_dir)

            elif algorithm is SegmentationAlgorithm.SLIC:
                result = segment_slic(rgb, vegetation, index=index)
                labels = result.labels
                surface = None
                plots.save_slic_diagnostics(rgb, result, algo_interim_dir)

            else:
                raise ValueError(f"Expects {algorithms} segmentation options; received {algorithm}")

            # Post-processing filters (independent: both start from the same labels)
            if FilterOptions.PROTOCOLS in filters:
                _apply_protocol_filter(rgb, labels, protocols, algo_processed_dir)

            if FilterOptions.STARSHAPER in filters:
                _apply_crown_filter(rgb, labels, surface, algo_interim_dir, algo_processed_dir)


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
    filters: list[FilterOptions] = typer.Option(
        list(DEFAULT_FILTERS),
        "--filter",
        case_sensitive=False,
        help="Post-processing filter(s) to apply independently; repeat the flag to select more "
        "than one. 'protocols' filters by every area protocol; 'starshaper' runs the crown "
        "filter (removes small segments, splits fused crowns). Defaults to starshaper only.",
    ),
    interim_dir: Path = typer.Option(INTERIM_DATA_DIR, help="Root directory for diagnostic PNGs."),
    processed_dir: Path = typer.Option(
        PROCESSED_DATA_DIR, help="Root directory for final crown-contour overlays."
    ),
) -> None:
    records = list(get_dataset(image_type=PIPELINE_IMAGE_TYPE, manifest_only=manifest_only))
    logger.info(
        f"Running segmentation pipeline for {len(records)} image(s), "
        f"algorithms={[a.value for a in algorithms]}, filters={[f.value for f in filters]}, "
        f"index={index.value}, "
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
                filters=tuple(filters),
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
