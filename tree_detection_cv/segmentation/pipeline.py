"""
Definitive segmentation pipeline.

    vegetation mask (NDVI, NGRDI or VARI) -> segmentation (watershed and/or SLIC)
    -> optional region fusion (--fusion) -> area-protocol filtering

For every image processed, every intermediate artifact is saved under data/interim/{image_stem}/{algorithm}/
And the final crown-contour overlay for every AreaProtocol is saved under data/processed/{image_stem}/{algorithm}/ for future use.
With --fusion, the folder is {algorithm}_{fusion} (e.g. watershed_boundary), so fused and unfused
results never overwrite each other.
"""

from __future__ import annotations

from pathlib import Path

from loguru import logger
import numpy as np
from tqdm import tqdm
import typer

from ..config import INTERIM_DATA_DIR, PROCESSED_DATA_DIR
from ..data.dataset import find_paired_record, get_dataset
from ..features.vegetation_index import RGB_INDEX_FUNCTIONS
from ..types.area_protocol import DEFAULT_AREA_PROTOCOLS, AreaProtocol
from ..types.fusion import FusionMethod
from ..types.image_record import ImageRecord
from ..types.image_types import ImageTypeEnum, strip_image_type_suffix
from ..types.segmentation_types import SegmentationAlgorithm
from ..types.vegetation_index import VegetationIndex
from . import plots
from .filter_by_protocol import filter_by_protocols
from .fusion import merge_segments
from .slic import apply_mask_rgb, segment_slic
from .superpixels import to_unit_rgb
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


def fuse_labels(
    rgb: np.ndarray,
    labels: np.ndarray,
    mask: np.ndarray,
    method: FusionMethod,
    params: dict | None = None,
) -> np.ndarray:
    """
    Merges adjacent segments of any segmentation (0 = background) with segmentation.fusion,
    reading colours from the vegetation-masked RGB in [0, 1] without per-channel stretch (the same
    input the SLIC fusion sees, so config.FUSION_PARAMS apply unchanged). NONE returns `labels` as is.
    """
    if method is FusionMethod.NONE:
        return labels
    masked = apply_mask_rgb(to_unit_rgb(rgb), mask)
    return merge_segments(masked, labels, method, params).labels


def run_pipeline_for_image(
    record: ImageRecord,
    algorithms: tuple[SegmentationAlgorithm, ...] = DEFAULT_ALGORITHMS,
    protocols: tuple[AreaProtocol, ...] = DEFAULT_AREA_PROTOCOLS,
    interim_dir: Path = INTERIM_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    index: VegetationIndex = VegetationIndex.NDVI,
    fusion: FusionMethod = FusionMethod.NONE,
) -> None:
    """
    Runs every requested algorithm for a single image, saving diagnostics and final overlays.
    `fusion` (default NONE) merges the segments of every algorithm before the area protocols.
    """
    rgb, vegetation = _load_rgb_index(record, index)
    image_stem = strip_image_type_suffix(record.file_name)

    with logger.contextualize(image=f" [image={record.file_name}]"):
        for algorithm in algorithms:
            folder = algorithm.value
            if fusion is not FusionMethod.NONE:
                folder = f"{algorithm.value}_{fusion.value}"
            algo_interim_dir = interim_dir / image_stem / folder
            algo_processed_dir = processed_dir / image_stem / folder

            if algorithm is SegmentationAlgorithm.WATERSHED:
                result = segment_watershed(rgb, vegetation, index=index)
                labels = result.labels
                plots.save_watershed_diagnostics(rgb, result, algo_interim_dir)
            else:
                result = segment_slic(rgb, vegetation, index=index)
                labels = result.labels
                plots.save_slic_diagnostics(rgb, result, algo_interim_dir)

            labels = fuse_labels(rgb, labels, result.ndvi_mask, fusion)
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
    fusion: FusionMethod = typer.Option(
        FusionMethod.NONE,
        "--fusion",
        case_sensitive=False,
        help="Region fusion after segmentation: none (default), boundary, constrained, "
        "rag_threshold or maxcov. Parameters come from config.FUSION_PARAMS.",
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
        f"fusion={fusion.value}, "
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
                fusion=fusion,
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