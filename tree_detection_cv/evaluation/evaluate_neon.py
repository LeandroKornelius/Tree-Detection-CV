"""
Evaluation of the pipeline on NeonTreeEvaluation (Weinstein et al.).

Ground truth: image-annotated crowns only (bounding boxes of the evaluation set). Every segment
becomes its axis-aligned bounding box; boxes are matched one-to-one with the Hungarian algorithm
maximizing IoU and a pair is valid with IoU >= `iou_threshold`. Paired GT = TP, unpaired GT = FN,
unpaired prediction = FP. Precision, recall and F1 are reported as the per-image mean (main
metric, as in the paper) and pooled, overall and per site, for the raw segmentation and after
the starshaper.

    from tree_detection_cv.evaluation.evaluate_neon import evaluate_neon
    from tree_detection_cv.evaluation.stages import make_profile
    results = evaluate_neon("my_run", profile=make_profile("neon", index="VARI"))
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

from loguru import logger
import numpy as np
from tqdm import tqdm

from ..config import (
    EVAL_IOU_THRESHOLD,
    EVAL_SWEEP_IOU_THRESHOLDS,
    REPORTS_DIR,
    VEGETATION_MASK_NORMALIZE,
    VEGETATION_MASK_THRESHOLD_CLIP,
)
from ..data.external_datasets import load_neon, neon_items
from ..segmentation.profile import get_profile
from ..types.eval_images import NeonEvalImage
from ..types.eval_stage import EvalStage
from ..types.image_match import ImageMatch
from ..types.pipeline_dataset import PipelineDataset
from ..types.segmentation_profile import SegmentationProfile
from ..types.segmentation_types import SegmentationAlgorithm
from .matching import box_areas, box_iou, hungarian_pairs, label_boxes, preds_per_gt
from .report import prepare_output_dir, write_instance_outputs
from .stages import segment, starshaper_labels

NEON_DIR_NAME = "neon"
DEFAULT_ALGORITHMS = (SegmentationAlgorithm.WATERSHED, SegmentationAlgorithm.SLIC)


def match_neon(image: NeonEvalImage, labels: np.ndarray) -> ImageMatch:
    """Matches the bounding boxes of the segments of `labels` with the annotated boxes."""
    pred_ids, pred_boxes, segment_areas = label_boxes(labels)
    pred_areas = box_areas(pred_boxes)
    iou = box_iou(image.boxes, pred_boxes)
    pair_gt, pair_pred, pair_iou = hungarian_pairs(iou)
    return ImageMatch(
        image_id=image.image_id,
        group=image.site,
        gt_ids=image.box_ids,
        gt_areas=box_areas(image.boxes),
        pred_ids=pred_ids,
        pred_areas=pred_areas,
        pred_ignorable=np.zeros(pred_ids.size, dtype=bool),
        pred_bbox_ratio=segment_areas / pred_areas,
        pair_gt=pair_gt,
        pair_pred=pair_pred,
        pair_iou=pair_iou,
        preds_per_gt=preds_per_gt(iou),
    )


def evaluate_neon(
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
    Evaluates `algorithms` on the NEON evaluation images and writes, for each algorithm and
    stage, matches.csv, per_image.csv, summary.json and sweep_iou.csv under
    `reports_dir/run_name/neon/<algorithm>/<stage>/`. Returns those tables keyed by
    (algorithm, stage).

    `profile` defaults to config.DATASET_PROFILES["neon"] (see `stages.make_profile` to change
    parameters, including the starshaper's); `normalize` and `threshold_clip` configure the
    vegetation mask. `overwrite=None` asks before replacing an existing run. `image_ids`
    restricts the evaluation to those images (e.g. the subset of `neon_stratified_sample`);
    `limit` evaluates only the first N images (quick tests). `progress=False` hides the
    progress bar.
    """
    profile = profile or get_profile(PipelineDataset.NEON)
    algorithms = [SegmentationAlgorithm(a) for a in algorithms]
    out_dir = prepare_output_dir(Path(reports_dir) / run_name / NEON_DIR_NAME, overwrite)

    matches: dict[tuple[SegmentationAlgorithm, EvalStage], list[ImageMatch]] = defaultdict(list)
    excluded: dict[tuple[SegmentationAlgorithm, EvalStage], list[dict]] = defaultdict(list)

    def exclude(algorithm, stages, image_id, error):
        logger.warning(
            f"NEON {image_id}: excluded from {algorithm.value} "
            f"({', '.join(s.value for s in stages)}): {type(error).__name__}: {error}"
        )
        for stage in stages:
            excluded[algorithm, stage].append({"image_id": image_id, "motivo": str(error)})

    items = neon_items()
    if image_ids is not None:
        wanted = {str(image_id) for image_id in image_ids}
        unknown = wanted - {image_id for image_id, _ in items}
        if unknown:
            raise ValueError(f"Not among the annotated NEON images on disk: {sorted(unknown)}")
        items = [item for item in items if item[0] in wanted]
    items = items[:limit]
    for image_id, _ in tqdm(items, desc="NEON", disable=not progress):
        image = load_neon(image_id)
        for algorithm in algorithms:
            try:
                result = segment(image.rgb, algorithm, profile, normalize, threshold_clip)
            except Exception as error:
                exclude(algorithm, tuple(EvalStage), image_id, error)
                continue
            matches[algorithm, EvalStage.RAW].append(match_neon(image, result.labels))
            try:
                filtered = starshaper_labels(result, profile.crown_filter)
            except Exception as error:
                exclude(algorithm, (EvalStage.STARSHAPER,), image_id, error)
                continue
            matches[algorithm, EvalStage.STARSHAPER].append(match_neon(image, filtered))

    results = {}
    for algorithm in algorithms:
        for stage in EvalStage:
            config = {
                "dataset": "NeonTreeEvaluation",
                "gt": "image-annotated crowns (benchmark_annotations.csv)",
                "algorithm": algorithm.value,
                "stage": stage.value,
                "image_ids": [i for i, _ in items] if image_ids is not None else None,
                "profile": profile.model_dump(mode="json"),
                "normalize": normalize,
                "threshold_clip": threshold_clip,
                "iou_threshold": iou_threshold,
                "imagens_excluidas": excluded[algorithm, stage],
            }
            results[algorithm.value, stage.value] = write_instance_outputs(
                out_dir / algorithm.value / stage.value,
                matches[algorithm, stage],
                iou_threshold,
                EVAL_SWEEP_IOU_THRESHOLDS,
                config,
            )
    logger.success(f"NEON evaluation saved to {out_dir}")
    return results
