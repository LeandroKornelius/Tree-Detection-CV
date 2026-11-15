"""
Evaluation of the pipeline on the test split of OAM-TCD (Veitch-Michaelis et al.).

Instances: the GT are the `tree` instances; IoU is computed pixel by pixel on the rasterized
masks, matching is one-to-one with the Hungarian algorithm maximizing IoU and a pair is valid
with IoU >= `iou_threshold`. Paired tree = TP, unpaired tree = FN. An unpaired prediction with
more than EVAL_CANOPY_IGNORE_FRAC of its area inside `canopy` polygons is IGNORED; any other
unpaired prediction is FP. Evaluated for the raw segmentation and after the starshaper.

Mask: the vegetation mask the pipeline builds before segmenting (not the union of the
segments) against the binarized semantic mask of the dataset, pixel precision/recall/F1.
Algorithms that threshold with the same method share the mask, which is then evaluated once.

    from tree_detection_cv.evaluation.evaluate_oam import evaluate_oam
    results = evaluate_oam("my_run")
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd
from tqdm import tqdm

from ..config import (
    EVAL_CANOPY_IGNORE_FRAC,
    EVAL_IOU_THRESHOLD,
    EVAL_SWEEP_IOU_THRESHOLDS,
    OAM_TCD_EVAL_SPLIT,
    REPORTS_DIR,
    VEGETATION_MASK_NORMALIZE,
    VEGETATION_MASK_THRESHOLD_CLIP,
)
from ..data.external_datasets import load_oam, oam_items
from ..segmentation.profile import get_profile
from ..types.eval_images import OamEvalImage
from ..types.eval_stage import EvalStage
from ..types.image_match import ImageMatch
from ..types.oam_sample import OamSample
from ..types.pipeline_dataset import PipelineDataset
from ..types.segmentation_profile import SegmentationProfile
from ..types.segmentation_types import SegmentationAlgorithm
from .matching import fraction_inside, hungarian_pairs, label_areas, mask_iou, preds_per_gt
from .metrics import FN, FP, TP, prf, summarize
from .report import prepare_output_dir, write_instance_outputs, write_json
from .stages import segment, starshaper_labels, threshold_method_of, vegetation_mask

OAM_DIR_NAME = "oam"
MASK_DIR_NAME = "mask"
DEFAULT_ALGORITHMS = (SegmentationAlgorithm.WATERSHED, SegmentationAlgorithm.SLIC)
NAN_MASK_METRICS = {"vegmask_precision": np.nan, "vegmask_recall": np.nan, "vegmask_f1": np.nan}


def canopy_fraction(image: OamEvalImage) -> float:
    """Canopy area over the area annotated as tree or canopy (pixels of the union); NaN if empty."""
    annotated = image.canopy.copy()
    for tree in image.trees:
        r0, c0, r1, c1 = tree.bbox
        annotated[r0:r1, c0:c1] |= tree.mask
    total = int(annotated.sum())
    return float(image.canopy.sum() / total) if total else float("nan")


def mask_row(image: OamEvalImage, mask: np.ndarray) -> dict:
    """Pixel TP/FP/FN and metrics of a vegetation mask against the semantic GT of the tile."""
    tp = int((mask & image.semantic).sum())
    fp = int((mask & ~image.semantic).sum())
    fn = int((~mask & image.semantic).sum())
    return {"image_id": image.image_id, "grupo": str(image.biome_id), TP: tp, FP: fp, FN: fn, **prf(tp, fp, fn)}


def match_oam(image: OamEvalImage, labels: np.ndarray, extra: dict[str, int | float]) -> ImageMatch:
    """Matches the segments of `labels` with the tree instances on their rasterized masks."""
    pred_ids, pred_areas = label_areas(labels)
    iou = mask_iou(image.trees, labels, pred_ids, pred_areas)
    pair_gt, pair_pred, pair_iou = hungarian_pairs(iou)
    in_canopy = fraction_inside(labels, image.canopy, pred_ids, pred_areas)
    return ImageMatch(
        image_id=image.image_id,
        group=str(image.biome_id),
        gt_ids=np.asarray(image.tree_ids, dtype=np.int64),
        gt_areas=np.asarray([tree.area for tree in image.trees], dtype=float),
        pred_ids=pred_ids,
        pred_areas=pred_areas,
        pred_ignorable=in_canopy > EVAL_CANOPY_IGNORE_FRAC,
        pair_gt=pair_gt,
        pair_pred=pair_pred,
        pair_iou=pair_iou,
        preds_per_gt=preds_per_gt(iou),
        extra=extra,
    )


def evaluate_oam(
    run_name: str,
    profile: SegmentationProfile | None = None,
    algorithms: Sequence[SegmentationAlgorithm] = DEFAULT_ALGORITHMS,
    normalize: bool = VEGETATION_MASK_NORMALIZE,
    threshold_clip: tuple[float, float] | None = VEGETATION_MASK_THRESHOLD_CLIP,
    iou_threshold: float = EVAL_IOU_THRESHOLD,
    overwrite: bool | None = None,
    image_ids: Sequence[str] | None = None,
    limit: int | None = None,
    reports_dir: Path = REPORTS_DIR,
    progress: bool = True,
) -> dict[tuple[str, str], dict]:
    """
    Evaluates `algorithms` on the OAM-TCD test split and writes, under
    `reports_dir/run_name/oam/`: `<algorithm>/<stage>/` with matches.csv, per_image.csv,
    summary.json (instances and mask) and sweep_iou.csv, and `mask/` with the per-image table
    and summary of each distinct vegetation mask. Returns the tables keyed by
    (algorithm, stage), plus ("mask", <mask name>).

    `profile` defaults to config.DATASET_PROFILES["oam_tcd"] (see `stages.make_profile` to
    change parameters, including the starshaper's); `normalize` and `threshold_clip` configure
    the vegetation mask. `overwrite=None` asks before replacing an existing run.
    `image_ids` restricts the evaluation to those images of the test split (e.g. the subset of
    `oam_stratified_sample`); `limit` evaluates only the first N images (quick tests). `progress=False` hides the progress bar.
    """
    profile = profile or get_profile(PipelineDataset.OAM_TCD)
    algorithms = [SegmentationAlgorithm(a) for a in algorithms]
    out_dir = prepare_output_dir(Path(reports_dir) / run_name / OAM_DIR_NAME, overwrite)

    # Algorithms thresholding with the same method build the same mask: evaluated once
    by_method = defaultdict(list)
    for algorithm in algorithms:
        by_method[threshold_method_of(profile, algorithm)].append(algorithm)
    mask_names = {
        algorithm: "+".join(a.value for a in group)
        for group in by_method.values()
        for algorithm in group
    }

    mask_rows: dict[str, list[dict]] = defaultdict(list)
    mask_excluded: dict[str, list[dict]] = defaultdict(list)
    matches: dict[tuple[SegmentationAlgorithm, EvalStage], list[ImageMatch]] = defaultdict(list)
    excluded: dict[tuple[SegmentationAlgorithm, EvalStage], list[dict]] = defaultdict(list)

    def exclude(algorithm, stages, image_id, error):
        logger.warning(
            f"OAM-TCD {image_id}: excluded from {algorithm.value} "
            f"({', '.join(s.value for s in stages)}): {type(error).__name__}: {error}"
        )
        for stage in stages:
            excluded[algorithm, stage].append({"image_id": image_id, "motivo": str(error)})

    items = oam_items(OamSample(OAM_TCD_EVAL_SPLIT))
    if image_ids is not None:
        wanted = {str(image_id) for image_id in image_ids}
        unknown = wanted - {image_id for image_id, _ in items}
        if unknown:
            raise ValueError(f"Not in the OAM-TCD {OAM_TCD_EVAL_SPLIT} split on disk: {sorted(unknown)}")
        items = [item for item in items if item[0] in wanted]
    items = items[:limit]
    for image_id, _ in tqdm(items, desc="OAM-TCD", disable=not progress):
        image = load_oam(image_id)
        base_extra = {"biome_id": image.biome_id, "frac_canopy": canopy_fraction(image)}

        mask_metrics = {}
        for group in by_method.values():
            name = mask_names[group[0]]
            try:
                mask = vegetation_mask(image.rgb, group[0], profile, normalize, threshold_clip)
            except Exception as error:
                logger.warning(
                    f"OAM-TCD {image_id}: excluded from the mask evaluation ({name}): "
                    f"{type(error).__name__}: {error}"
                )
                mask_excluded[name].append({"image_id": image_id, "motivo": str(error)})
                continue
            row = mask_row(image, mask)
            mask_rows[name].append(row)
            mask_metrics[name] = {f"vegmask_{m}": row[m] for m in ("precision", "recall", "f1")}

        for algorithm in algorithms:
            extra = {**base_extra, **mask_metrics.get(mask_names[algorithm], NAN_MASK_METRICS)}
            try:
                result = segment(image.rgb, algorithm, profile, normalize, threshold_clip)
            except Exception as error:
                exclude(algorithm, tuple(EvalStage), image_id, error)
                continue
            matches[algorithm, EvalStage.RAW].append(match_oam(image, result.labels, extra))
            try:
                filtered = starshaper_labels(result, profile.crown_filter)
            except Exception as error:
                exclude(algorithm, (EvalStage.STARSHAPER,), image_id, error)
                continue
            matches[algorithm, EvalStage.STARSHAPER].append(match_oam(image, filtered, extra))

    base_config = {
        "dataset": "OAM-TCD",
        "split": OAM_TCD_EVAL_SPLIT,
        "image_ids": [image_id for image_id, _ in items] if image_ids is not None else None,
        "profile": profile.model_dump(mode="json"),
        "normalize": normalize,
        "threshold_clip": threshold_clip,
    }
    results = {}

    # Vegetation masks
    mask_dir = out_dir / MASK_DIR_NAME
    mask_dir.mkdir()
    mask_summaries, mask_tables = {}, []
    for group in by_method.values():
        name = mask_names[group[0]]
        table = pd.DataFrame(mask_rows[name], columns=["image_id", "grupo", TP, FP, FN, "precision", "recall", "f1"])
        mask_summaries[name] = {
            "threshold_method": threshold_method_of(profile, group[0]).value,
            "unidade": "pixels",
            "imagens_excluidas": mask_excluded[name],
            **summarize(table),
        }
        mask_tables.append(table.assign(mascara=name))
        results[MASK_DIR_NAME, name] = {"per_image": table, "summary": mask_summaries[name]}
    all_masks = pd.concat(mask_tables, ignore_index=True)
    all_masks[["mascara", *all_masks.columns[:-1]]].to_csv(mask_dir / "per_image.csv", index=False)
    write_json(mask_dir / "summary.json", {"config": base_config, "mascara": mask_summaries})

    # Instances
    for algorithm in algorithms:
        for stage in EvalStage:
            config = {
                **base_config,
                "algorithm": algorithm.value,
                "stage": stage.value,
                "iou_threshold": iou_threshold,
                "canopy_ignore_frac": EVAL_CANOPY_IGNORE_FRAC,
                "imagens_excluidas": excluded[algorithm, stage],
            }
            mask_name = mask_names[algorithm]
            results[algorithm.value, stage.value] = write_instance_outputs(
                out_dir / algorithm.value / stage.value,
                matches[algorithm, stage],
                iou_threshold,
                EVAL_SWEEP_IOU_THRESHOLDS,
                config,
                extra_summary={"mascara": {"nome": mask_name, **mask_summaries[mask_name]}},
            )
    logger.success(f"OAM-TCD evaluation saved to {out_dir}")
    return results
