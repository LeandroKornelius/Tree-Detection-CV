"""
Definitive segmentation pipeline.

    vegetation mask (NDVI, NGRDI, VARI or ExG) -> segmentation (watershed and/or SLIC)
    -> post-processing: area protocols and/or starshaper (minimum-area cut of the profile,
       then crown filter: SMALL removed, LARGE_CANDIDATE split), each applied independently
       to the same segmentation

`--dataset` selects the images and the segmentation profile (config.DATASET_PROFILES):
    cerrado   project imagery of data/raw (manifest), config.py defaults
    neon      NeonTreeEvaluation plots with field crowns, parameters of the NEON searches
    oam_tcd   OAM-TCD images of the official test split (--oam-images), parameters of the
              OAM-TCD searches

For every image processed, every intermediate artifact is saved under
data/interim/{dataset}/{image}/{algorithm}/ and the final crown-contour overlay for every
selected filter (one per AreaProtocol, one for the starshaper) under
data/processed/{dataset}/{image}/{algorithm}/.
"""

from __future__ import annotations

from functools import partial
from pathlib import Path

from loguru import logger
import numpy as np
from tqdm import tqdm
import typer

from .config import (
    INTERIM_DATA_DIR,
    PROCESSED_DATA_DIR,
    VEGETATION_MASK_NORMALIZE,
    VEGETATION_MASK_THRESHOLD_CLIP,
)
from .data.dataset import find_paired_record, get_dataset
from .data.external_datasets import dataset_items, load_rgb
from .features.vegetation_index import RGB_INDEX_FUNCTIONS
from .postprocessing.area_filter import filter_by_protocols, remove_small_segments
from .postprocessing.crown_filter import apply_classes, run_crown_filter
from .postprocessing.split import split_large_segments
from .segmentation.profile import get_profile, segment_with_profile
from .types.area_protocol import DEFAULT_AREA_PROTOCOLS, AreaProtocol
from .types.filter_types import FilterOptions
from .types.image_record import ImageRecord
from .types.external_dataset import ExternalDataset
from .types.image_types import ImageTypeEnum, strip_image_type_suffix
from .types.oam_sample import OamSample
from .types.pipeline_dataset import PipelineDataset
from .types.segment_class import SegmentClass
from .types.segmentation_profile import CrownFilterProfile, SegmentationProfile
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
    crown_filter: CrownFilterProfile,
    interim_dir: Path,
    processed_dir: Path,
) -> None:
    """
    Removes the segments below the profile's minimum area, classifies the remaining ones,
    splits the LARGE_CANDIDATE ones and removes the SMALL ones. Saves the class table and
    class overlay (interim) and the final contours (processed).
    """
    if crown_filter.min_area is not None:
        n_before = len(np.unique(labels[labels > 0]))
        labels = remove_small_segments(labels, crown_filter.min_area)
        n_removed = n_before - len(np.unique(labels[labels > 0]))
        logger.info(f"Area cut: {n_removed} of {n_before} segments below {crown_filter.min_area} px removed")
        if not labels.any():
            logger.warning("No segment left after the area cut; crown filter skipped.")
            return

    crown = run_crown_filter(
        labels,
        k_small=crown_filter.k_small,
        k_large=crown_filter.k_large,
        criterion=crown_filter.criterion,
        min_segments=crown_filter.min_segments,
    )
    counts = crown.counts()
    logger.info(f"Crown filter classes: {counts.to_dict()}")

    interim_dir.mkdir(parents=True, exist_ok=True)
    crown.table.to_csv(interim_dir / "crown_filter_table.csv")
    plots.save_crown_filter_classes(rgb, labels, crown.table, interim_dir / "crown_filter_classes.png")

    # Split first: new parts get fresh ids (absent from the table), SMALL ids are untouched
    split_labels, _ = split_large_segments(labels, crown, surface=surface)
    final_labels = apply_classes(split_labels, crown.table, remove=(SegmentClass.SMALL,))
    plots.save_labels_contour_overlay(rgb, final_labels, processed_dir / "crown_filter.png")


def run_pipeline_for_rgb(
    rgb: np.ndarray,
    image_dir: Path,
    profile: SegmentationProfile,
    index_raster: np.ndarray | None = None,
    algorithms: tuple[SegmentationAlgorithm, ...] = DEFAULT_ALGORITHMS,
    protocols: tuple[AreaProtocol, ...] = DEFAULT_AREA_PROTOCOLS,
    interim_dir: Path = INTERIM_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    filters: tuple[FilterOptions, ...] = DEFAULT_FILTERS,
    normalize: bool = VEGETATION_MASK_NORMALIZE,
    threshold_clip: tuple[float, float] | None = VEGETATION_MASK_THRESHOLD_CLIP,
) -> None:
    """
    Runs every requested algorithm with `profile` on one image, saving interim diagnostics and
    final overlays under `image_dir` (relative to both roots). Each selected filter is applied
    independently to the same segmentation labels. `index_raster` holds the profile's index
    when already computed (required for NDVI); `normalize` and `threshold_clip` configure the
    vegetation mask.
    """
    if not filters:
        logger.warning("No post-processing filter selected; only the segmentation will be saved.")

    for algorithm in algorithms:
        algo_interim_dir = interim_dir / image_dir / algorithm.value
        algo_processed_dir = processed_dir / image_dir / algorithm.value

        # Segmentation
        result = segment_with_profile(
            rgb, algorithm, profile, index_raster,
            normalize=normalize, threshold_clip=threshold_clip,
        )
        labels = result.labels
        if algorithm is SegmentationAlgorithm.WATERSHED:
            surface = result.surface
            plots.save_watershed_diagnostics(rgb, result, algo_interim_dir)
        else:
            surface = None
            plots.save_slic_diagnostics(rgb, result, algo_interim_dir)

        # Post-processing filters (independent: both start from the same labels)
        if FilterOptions.PROTOCOLS in filters:
            _apply_protocol_filter(rgb, labels, protocols, algo_processed_dir)

        if FilterOptions.STARSHAPER in filters:
            _apply_crown_filter(
                rgb, labels, surface, profile.crown_filter, algo_interim_dir, algo_processed_dir
            )


def run_pipeline_for_image(
    record: ImageRecord,
    profile: SegmentationProfile | None = None,
    **options,
) -> None:
    """
    Pipeline on one image of the project dataset (data/raw), with the cerrado profile unless
    another is given; `options` as in run_pipeline_for_rgb.
    """
    profile = profile or get_profile(PipelineDataset.CERRADO)
    rgb, vegetation = _load_rgb_index(record, profile.index)
    image_stem = strip_image_type_suffix(record.file_name)
    with logger.contextualize(image=f" [image={record.file_name}]"):
        image_dir = Path(PipelineDataset.CERRADO.value) / image_stem
        run_pipeline_for_rgb(rgb, image_dir, profile, vegetation, **options)


def run_pipeline_for_external(
    dataset: ExternalDataset, image_id: str, profile: SegmentationProfile, **options
) -> None:
    """Pipeline on one NEON or OAM-TCD image; `options` as in run_pipeline_for_rgb."""
    rgb = load_rgb(dataset, image_id)
    with logger.contextualize(image=f" [image={dataset.value}/{image_id}]"):
        run_pipeline_for_rgb(rgb, Path(dataset.value) / image_id, profile, **options)


def _resolve_threshold_clip(
    normalize: bool,
    threshold_clip: tuple[float, float] | None,
    no_threshold_clip: bool,
) -> tuple[float, float] | None:
    """Clip of the vegetation mask from the CLI options; config value when none is given."""
    if no_threshold_clip and threshold_clip is not None:
        raise typer.BadParameter("Use either --threshold-clip or --no-threshold-clip, not both.")
    if no_threshold_clip:
        return None
    clip = threshold_clip if threshold_clip is not None else VEGETATION_MASK_THRESHOLD_CLIP
    if clip is None:
        return None
    if not normalize:
        raise typer.BadParameter(
            "The threshold clip is in normalized units: with --no-normalize, "
            "also pass --no-threshold-clip."
        )
    if not 0.0 <= clip[0] < clip[1] <= 1.0:
        raise typer.BadParameter(f"--threshold-clip needs 0 <= min < max <= 1, got {clip}.")
    return tuple(clip)


@app.command()
def main(
    dataset: PipelineDataset = typer.Option(
        PipelineDataset.CERRADO,
        "--dataset",
        case_sensitive=False,
        help="Images to process and segmentation profile to use (config.DATASET_PROFILES): "
        "'cerrado' (data/raw, config defaults), 'neon' or 'oam_tcd' (best configuration of "
        "the parameter searches).",
    ),
    manifest_only: bool = typer.Option(
        True,
        help="cerrado only: restrict to the images listed in the manifest (default) or process "
        "every image found on disk.",
    ),
    limit: int | None = typer.Option(None, help="Process only the first N images."),
    oam_images: OamSample = typer.Option(
        OamSample.TEST,
        "--oam-images",
        help="oam_tcd only: 'test' (official test split, default), 'groups' (groups.csv) or "
        "'train' (train split without the parameter-search images); only images on disk are "
        "processed.",
    ),
    algorithms: list[SegmentationAlgorithm] = typer.Option(
        list(DEFAULT_ALGORITHMS),
        "--algorithm",
        help="Segmentation algorithm(s) to run; repeat the flag to select more than one. "
        "Defaults to running both.",
    ),
    index: VegetationIndex | None = typer.Option(
        None,
        "--index",
        case_sensitive=False,
        help="Replaces the profile's vegetation index (cerrado: NDVI; neon and oam_tcd: ExG). "
        "NDVI uses the paired NDVI raster and is only available for cerrado; the other "
        "indices are computed from the RGB image.",
    ),
    filters: list[FilterOptions] = typer.Option(
        list(DEFAULT_FILTERS),
        "--filter",
        case_sensitive=False,
        help="Post-processing filter(s) to apply independently; repeat the flag to select more "
        "than one. 'protocols' filters by every area protocol; 'starshaper' runs the crown "
        "filter (removes small segments, splits fused crowns). Defaults to starshaper only.",
    ),
    normalize: bool = typer.Option(
        VEGETATION_MASK_NORMALIZE,
        "--normalize/--no-normalize",
        help="Vegetation mask: 2-98 percentile normalization of the index before the threshold "
        "(config.VEGETATION_MASK_NORMALIZE by default). Without it, use --no-threshold-clip.",
    ),
    threshold_clip: tuple[float, float] | None = typer.Option(
        None,
        "--threshold-clip",
        help="Vegetation mask: bounds of the threshold in normalized units, e.g. "
        "'--threshold-clip 0.1 0.9' (config.VEGETATION_MASK_THRESHOLD_CLIP by default).",
    ),
    no_threshold_clip: bool = typer.Option(
        False, "--no-threshold-clip", help="Vegetation mask: threshold without bounds."
    ),
    interim_dir: Path = typer.Option(INTERIM_DATA_DIR, help="Root directory for diagnostic PNGs."),
    processed_dir: Path = typer.Option(
        PROCESSED_DATA_DIR, help="Root directory for final crown-contour overlays."
    ),
) -> None:
    profile = get_profile(dataset)
    if index is not None:
        if dataset is not PipelineDataset.CERRADO and not index.is_rgb_only:
            raise typer.BadParameter(f"{dataset.value} has no NIR band: NDVI is not available.")
        profile = profile.model_copy(update={"index": index})
    clip = _resolve_threshold_clip(normalize, threshold_clip, no_threshold_clip)

    options = dict(
        algorithms=tuple(algorithms),
        interim_dir=interim_dir,
        processed_dir=processed_dir,
        filters=tuple(filters),
        normalize=normalize,
        threshold_clip=clip,
    )
    if dataset is PipelineDataset.CERRADO:
        records = list(get_dataset(image_type=PIPELINE_IMAGE_TYPE, manifest_only=manifest_only))
        jobs = [
            (record.file_name, partial(run_pipeline_for_image, record, profile))
            for record in records[:limit]
        ]
    else:
        external = ExternalDataset(dataset.value)
        jobs = [
            (image_id, partial(run_pipeline_for_external, external, image_id, profile))
            for image_id, _ in dataset_items(external, oam_images)[:limit]
        ]

    logger.info(
        f"Running segmentation pipeline on {dataset.value} for {len(jobs)} image(s), "
        f"algorithms={[a.value for a in algorithms]}, filters={[f.value for f in filters]}, "
        f"profile={profile.model_dump(mode='json')}, "
        f"vegetation_mask(normalize={normalize}, threshold_clip={clip})"
    )

    n_failed = 0
    for name, job in tqdm(jobs):
        try:
            job(**options)
        except Exception:
            n_failed += 1
            logger.exception(f"Pipeline failed for '{name}'; skipping.")

    if n_failed:
        logger.warning(f"Segmentation pipeline complete with {n_failed}/{len(jobs)} failure(s).")
    else:
        logger.success(f"Segmentation pipeline complete for {len(jobs)} image(s).")


if __name__ == "__main__":
    app()
