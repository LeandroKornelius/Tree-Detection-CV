"""
Full-pipeline evaluation on the external datasets with ground truth (NEON, OAM-TCD).

    RGB -> vegetation index (NGRDI, VARI, ExG) -> threshold method (all of ThresholdMethod)
        -> segmentation (Watershed, SLIC)
        -> post-processing: none | P1..P4 | crown_small | crown_split
        -> metrics against the reference crowns

Every pixel parameter of the pipeline was tuned on the project's drone images, so it is
rescaled to the external GSD (`scale_params`): lengths by f = PROJECT_GSD_M / gsd, areas by
f². The crown filter needs no rescaling, since its thresholds are per-image statistics.

The segmentation runs once per (index, method, algorithm); every filter reuses its labels.
Nothing of the pipeline is re-implemented: `run_stages` only calls the package functions.

Outputs in EXTERNAL_EVAL_DIR/<run>/:
    parts/{dataset}_{image}.csv   rows of one image, written as soon as it is done (resume)
    results.csv                   one row per image x index x method x algorithm x filter
    sweep.csv                     k sweep of the large-crown flag, one row per segmentation x criterion x k
    summary.csv                   pooled metrics per dataset x configuration
    params.json                   rescaled parameters of every dataset
    figures/                      written by the `figures` command

Metrics:
    mask        recall of the reference crowns; precision/IoU only with polygon GT (OAM-TCD),
                since boxes (NEON) contain background and not every tree is boxed
    delineation Tong & Zhang (2025): accuracy (IoU > 0.5), P/R/F1, over-segmented, missed, R², rRMSE
    filter      classes, small fraction, small segments matching a crown, large-flag confusion

Usage:
    python -m tree_detection_cv.evaluation.evaluate_external select-neon
    python -m tree_detection_cv.evaluation.evaluate_external run --run-name full
    python -m tree_detection_cv.evaluation.evaluate_external figures --run-name full
"""

from __future__ import annotations

from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import re
from time import perf_counter

from loguru import logger
import numpy as np
import pandas as pd
import rasterio
from scipy import ndimage as ndi
import typer

from .. import config
from ..config import EXTERNAL_DATA_DIR, EXTERNAL_EVAL_DIR, PROJECT_GSD_M, PROJECT_IMAGE_SIDE_PX
from ..data.ground_truth import gt_from_boxes
from ..features.vegetation_index import RGB_INDEX_FUNCTIONS
from ..postprocessing.area_filter import filter_by_protocol, protocol_classes
from ..postprocessing.crown_filter import apply_classes, run_crown_filter
from ..postprocessing.descriptors import DESCRIPTOR_COLUMNS
from ..postprocessing.split import split_large_segments
from ..segmentation.slic import segment_slic
from ..segmentation.watershed import segment_watershed
from ..types.area_protocol import DEFAULT_AREA_PROTOCOLS, AreaProtocol
from ..types.eval_image import EvalImage
from ..types.external_dataset import ExternalDataset
from ..types.ground_truth import GroundTruth, GTCrown
from ..types.pipeline_stages import PipelineStages
from ..types.scaled_params import ScaledParams
from ..types.segment_class import SegmentClass
from ..types.segmentation_types import SegmentationAlgorithm
from ..types.threshold_methods import ThresholdMethod
from ..types.vegetation_index import VegetationIndex
from .delineation import delineation_metrics
from .flag_metrics import COUNT_COLUMNS, _rates, flag_confusion, small_removal_errors, sweep_k
from .matching import count_contained_gt, excluded_segments, match_one_to_one, overlap_pairs

NEON_RGB_DIR = EXTERNAL_DATA_DIR / "neontree" / "evaluation" / "evaluation" / "RGB"
NEON_ANNOTATIONS = NEON_RGB_DIR / "benchmark_annotations.csv"
NEON_SELECTION = EXTERNAL_DATA_DIR / "neontree" / "selection.csv"
NEON_GSD_M = 0.10

OAM_DIR = EXTERNAL_DATA_DIR / "oam_tcd"
OAM_SELECTION = OAM_DIR / "selection.csv"
OAM_GSD_M = 0.10

EVAL_INDICES: tuple[VegetationIndex, ...] = (
    VegetationIndex.NGRDI,
    VegetationIndex.VARI,
    VegetationIndex.EXG,
)
EVAL_ALGORITHMS: tuple[SegmentationAlgorithm, ...] = tuple(SegmentationAlgorithm)
CROWN_FILTERS: tuple[str, ...] = ("crown_small", "crown_split")
FILTERS: tuple[str, ...] = ("none", *(p.name for p in DEFAULT_AREA_PROTOCOLS), *CROWN_FILTERS)
KEY_COLUMNS = ["dataset", "image_id", "group", "index", "method", "algorithm"]
CONFIG_COLUMNS = ["dataset", "index", "method", "algorithm", "filter"]


# ══════════════════════════════════════════════════════════════════════════════
# Scale
# ══════════════════════════════════════════════════════════════════════════════


def _odd(value: float) -> int:
    n = max(3, int(round(value)))
    return n if n % 2 else n + 1


def scale_params(
    gsd_m: float, image_shape: tuple[int, int], project_gsd_m: float = PROJECT_GSD_M
) -> ScaledParams:
    """
    Rescales the config's pixel parameters from the project GSD to `gsd_m`.

    The SLIC superpixel keeps the project's ground area: the project images have
    PROJECT_IMAGE_SIDE_PX² px split into SLIC_N_SEGMENTS superpixels.
    """
    f = project_gsd_m / gsd_m
    area = f**2

    def rescaled(model, **fields):
        return type(model).model_validate(model.model_dump() | fields)

    local = config.THRESHOLD_LOCAL
    threshold_params = {
        ThresholdMethod.LOCAL: rescaled(local, block_size=_odd(local.block_size * f)),
        ThresholdMethod.NIBLACK: rescaled(
            config.THRESHOLD_NIBLACK, window_size=_odd(config.THRESHOLD_NIBLACK.window_size * f)
        ),
        ThresholdMethod.SAUVOLA: rescaled(
            config.THRESHOLD_SAUVOLA, window_size=_odd(config.THRESHOLD_SAUVOLA.window_size * f)
        ),
        ThresholdMethod.MULTIOTSU: config.THRESHOLD_MULTIOTSU,
    }
    protocols = tuple(
        AreaProtocol(
            name=p.name,
            description=p.description,
            min_area=int(round(p.min_area * area)),
            max_area=int(round(p.max_area * area)),
        )
        for p in DEFAULT_AREA_PROTOCOLS
    )
    superpixel_px = PROJECT_IMAGE_SIDE_PX**2 / config.SLIC_N_SEGMENTS * area
    return ScaledParams(
        length_factor=f,
        min_distance=max(1, int(round(config.WATERSHED_MIN_DISTANCE * f))),
        min_object_size=max(1, int(round(config.VEGETATION_MASK_MIN_OBJECT_SIZE * area))),
        slic_n_segments=max(1, int(round(image_shape[0] * image_shape[1] / superpixel_px))),
        threshold_params=threshold_params,
        protocols=protocols,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Datasets
# ══════════════════════════════════════════════════════════════════════════════


def neon_site(name: str) -> str | None:
    """'ABBY_003_2018.tif' and '2018_SJER_3_..._image_303.tif' -> site code; None otherwise."""
    match = re.match(r"(?:\d{4}_)?([A-Z]{4})_", name)
    return match.group(1) if match else None


def select_neon(n: int = 30, min_trees: int = 10, seed: int = 0) -> pd.DataFrame:
    """
    One image per NEON site first, then a second per site, ... until `n` images.
    Only images on disk with at least `min_trees` boxes and a site code are eligible.
    """
    ann = pd.read_csv(NEON_ANNOTATIONS)
    pool = ann.groupby("image_path").size().rename("n_trees").reset_index()
    pool["site"] = pool["image_path"].map(neon_site)
    pool = pool[
        pool["site"].notna()
        & (pool["n_trees"] >= min_trees)
        & pool["image_path"].map(lambda p: (NEON_RGB_DIR / p).exists())
    ]
    pool = pool.sample(frac=1.0, random_state=seed)
    pool["rank"] = pool.groupby("site").cumcount()
    return pool.sort_values("rank", kind="stable").head(n).drop(columns="rank")


def _read_rgb(path: Path) -> np.ndarray:
    with rasterio.open(path) as src:
        return src.read()[:3].transpose(1, 2, 0).astype(np.uint8, copy=False)


def load_neon(image_path: str) -> EvalImage:
    rgb = _read_rgb(NEON_RGB_DIR / image_path)
    ann = pd.read_csv(NEON_ANNOTATIONS)
    boxes = ann.loc[ann["image_path"] == image_path, ["xmin", "ymin", "xmax", "ymax"]]
    gt = gt_from_boxes(boxes.to_numpy(float), rgb.shape[:2])
    return EvalImage(
        dataset=ExternalDataset.NEON,
        image_id=image_path,
        group=neon_site(image_path) or "unknown",
        rgb=rgb,
        gt=gt,
        gsd_m=NEON_GSD_M,
    )


def load_oam_tcd(image_id: str, group: str = "unknown") -> EvalImage:
    """
    Individual trees become the reference crowns; canopy groups, crowds and no-data
    pixels (R = G = B = 0) go to the ignore mask.
    """
    from .evaluate_oamtcd import load_ground_truth

    rgb = _read_rgb(next((OAM_DIR / "images").glob(f"{image_id}.*")))
    h, w = rgb.shape[:2]
    trees, ignore, _ = load_ground_truth(OAM_DIR / "annotations" / f"{image_id}.json", h, w)
    ignore = ignore | (rgb.sum(axis=-1) == 0)

    crowns = []
    for lab, sl in enumerate(ndi.find_objects(trees), start=1):
        if sl is not None:
            bbox = (sl[0].start, sl[1].start, sl[0].stop, sl[1].stop)
            crowns.append(GTCrown(bbox=bbox, mask=trees[sl] == lab, is_box=False))
    gt = GroundTruth(crowns=crowns, image_shape=(h, w), ignore_mask=ignore)
    return EvalImage(
        dataset=ExternalDataset.OAM_TCD, image_id=str(image_id), group=group, rgb=rgb, gt=gt,
        gsd_m=OAM_GSD_M,
    )


def dataset_items(dataset: ExternalDataset) -> list[tuple[str, str]]:
    """(image_id, group) of the selected images of `dataset`."""
    if dataset is ExternalDataset.NEON:
        if not NEON_SELECTION.exists():
            raise typer.BadParameter(f"{NEON_SELECTION} not found; run `select-neon` first.")
        sel = pd.read_csv(NEON_SELECTION)
        return list(zip(sel["image_path"], sel["site"]))
    if not OAM_SELECTION.exists():
        raise typer.BadParameter(f"{OAM_SELECTION} not found; run download_oam_tcd first.")
    sel = pd.read_csv(OAM_SELECTION)
    groups = sel["biome_name"].fillna("biome " + sel["biome"].astype(str))
    return [(str(i), g) for i, g in zip(sel["image_id"], groups)]


def load_item(dataset: ExternalDataset, image_id: str, group: str) -> EvalImage:
    if dataset is ExternalDataset.NEON:
        return load_neon(image_id)
    return load_oam_tcd(image_id, group)


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline stages
# ══════════════════════════════════════════════════════════════════════════════


def run_stages(
    rgb: np.ndarray,
    index_raster: np.ndarray,
    index: VegetationIndex,
    method: ThresholdMethod,
    algorithm: SegmentationAlgorithm,
    params: ScaledParams,
) -> PipelineStages:
    """One configuration, every stage kept: mask, raw segments, crown filter, every filter."""
    common = dict(
        threshold_method=method,
        min_object_size=params.min_object_size,
        index=index,
        threshold_params=params.threshold_params,
    )
    if algorithm is SegmentationAlgorithm.WATERSHED:
        result = segment_watershed(rgb, index_raster, min_distance=params.min_distance, **common)
        surface = result.surface
    else:
        result = segment_slic(rgb, index_raster, n_segments=params.slic_n_segments, **common)
        surface = None
    labels = result.labels

    crown = run_crown_filter(labels)
    split_labels, _ = split_large_segments(labels, crown, surface=surface)

    filtered = {"none": labels}
    classes = {}
    for protocol in params.protocols:
        filtered[protocol.name] = filter_by_protocol(labels, protocol).labels
        classes[protocol.name] = protocol_classes(labels, protocol)
    filtered["crown_small"] = apply_classes(labels, crown.table)
    filtered["crown_split"] = apply_classes(split_labels, crown.table)
    classes["crown_small"] = classes["crown_split"] = crown.table

    return PipelineStages(
        index=index,
        method=method,
        method_used=result.threshold_method,
        algorithm=algorithm,
        index_raster=index_raster,
        mask=result.mask,
        raw_labels=labels,
        crown=crown,
        filtered=filtered,
        classes=classes,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Metrics
# ══════════════════════════════════════════════════════════════════════════════


def gt_cover(gt: GroundTruth) -> np.ndarray:
    """Union of every reference crown, as a full-image boolean mask."""
    cover = np.zeros(gt.image_shape, dtype=bool)
    for crown in gt.crowns:
        r0, c0, r1, c1 = crown.bbox
        cover[r0:r1, c0:c1] |= crown.mask
    return cover


def mask_metrics(mask: np.ndarray, gt: GroundTruth) -> dict:
    """
    Recall of the reference crowns by the vegetation mask. Precision and IoU only
    for polygon GT: a box (NEON) always holds background, and unboxed trees exist.
    """
    cover = gt_cover(gt)
    valid = np.ones(gt.image_shape, bool) if gt.ignore_mask is None else ~gt.ignore_mask
    tp = int((mask & cover & valid).sum())
    fn = int((~mask & cover & valid).sum())
    out = {"mask_recall": tp / (tp + fn) if tp + fn else np.nan,
           "mask_precision": np.nan, "mask_iou": np.nan,
           "mask_fraction": float(mask[valid].mean()) if valid.any() else np.nan}
    if gt.crowns and not any(c.is_box for c in gt.crowns):
        fp = int((mask & ~cover & valid).sum())
        out["mask_precision"] = tp / (tp + fp) if tp + fp else np.nan
        out["mask_iou"] = tp / (tp + fp + fn) if tp + fp + fn else np.nan
    return out


def _class_summary(table: pd.DataFrame) -> dict:
    counts = table["segment_class"].value_counts()
    out = {f"n_{c.value}": int(counts.get(c.value, 0)) for c in SegmentClass}
    out["small_fraction"] = out["n_small"] / len(table) if len(table) else np.nan
    return out


def score_stages(stages: PipelineStages, gt: GroundTruth) -> tuple[list[dict], pd.DataFrame]:
    """One metrics row per filter, plus the k sweep of the large flag for this segmentation."""
    raw = stages.raw_labels
    raw_pairs = overlap_pairs(raw, gt)
    raw_matches = match_one_to_one(raw_pairs)
    n_contained = count_contained_gt(raw, gt, raw_pairs)
    excluded = excluded_segments(raw, gt)

    common = {
        "status": "ok",
        "method_used": stages.method_used.value,
        "n_segments_raw": int(len(np.unique(raw[raw > 0]))),
        "crown_small_valid": stages.crown.t_small.valid,
        "crown_large_valid": stages.crown.t_large_size.valid,
    } | mask_metrics(stages.mask, gt)

    rows = []
    for name, labels in stages.filtered.items():
        excl = excluded_segments(labels, gt)
        pairs = raw_pairs if name == "none" else None
        row = {"filter": name} | common | delineation_metrics(
            labels, gt, pairs=pairs, exclude_labels=excl.index[excl.to_numpy()]
        )
        table = stages.classes.get(name)
        if table is not None:
            flag = flag_confusion(table, n_contained, excluded)
            row |= {f"flag_{k}": flag[k] for k in (*COUNT_COLUMNS, "precision", "recall")}
            row |= small_removal_errors(table, raw_matches) | _class_summary(table)
        rows.append(row)

    sweep = sweep_k(stages.crown.table[list(DESCRIPTOR_COLUMNS)], n_contained, excluded)
    return rows, sweep


def evaluate_image(
    item: EvalImage,
    indices: Iterable[VegetationIndex] = EVAL_INDICES,
    methods: Iterable[ThresholdMethod] = tuple(ThresholdMethod),
    algorithms: Iterable[SegmentationAlgorithm] = EVAL_ALGORITHMS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every configuration on one image. A failing configuration gives one `status=error` row."""
    params = scale_params(item.gsd_m, item.rgb.shape[:2])
    rows, sweeps = [], []
    for index in indices:
        raster = RGB_INDEX_FUNCTIONS[index](item.rgb)
        for method in methods:
            for algorithm in algorithms:
                key = dict(zip(KEY_COLUMNS, (item.dataset.value, item.image_id, item.group,
                                             index.value, method.value, algorithm.value)))
                start = perf_counter()
                try:
                    stages = run_stages(item.rgb, raster, index, method, algorithm, params)
                    filter_rows, sweep = score_stages(stages, item.gt)
                except Exception as exc:  # one bad configuration must not stop the grid
                    rows.append(key | {"filter": None, "status": "error",
                                       "error": f"{type(exc).__name__}: {exc}"[:300]})
                    continue
                seconds = perf_counter() - start
                rows += [key | r | {"seconds": seconds} for r in filter_rows]
                sweeps.append(sweep.assign(**key))
    sweep_df = pd.concat(sweeps, ignore_index=True) if sweeps else pd.DataFrame()
    return pd.DataFrame(rows), sweep_df


# ══════════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════════


def summarize(results: pd.DataFrame, by: list[str] = CONFIG_COLUMNS) -> pd.DataFrame:
    """
    Pooled metrics per configuration: accuracy = Σ correct / Σ reference crowns; the
    flag rates come from the summed counts. P/R/F1 are means over images (as in the article,
    they are already means over matched crowns). `n_images` counts successful images only.
    """
    ok = results[results["status"] == "ok"]
    grouped = ok.groupby(by, dropna=False)
    out = grouped.agg(
        n_images=("image_id", "nunique"),
        n_reference=("n_reference", "sum"),
        n_correct=("n_correct", "sum"),
        n_segments=("n_segments", "sum"),
        precision=("precision", "mean"),
        recall=("recall", "mean"),
        f1=("f1", "mean"),
        over_segmented=("over_segmented", "sum"),
        missed=("missed", "sum"),
        mask_recall=("mask_recall", "mean"),
        mask_precision=("mask_precision", "mean"),
        mask_iou=("mask_iou", "mean"),
        # min_count=1: NaN (not 0) for filters without a class table ("none")
        n_small=("n_small", lambda s: s.sum(min_count=1)),
        n_small_matched=("n_small_matched", lambda s: s.sum(min_count=1)),
        small_fraction=("small_fraction", "mean"),
        seconds=("seconds", "mean"),
    ).reset_index()
    out["accuracy"] = out["n_correct"] / out["n_reference"]
    out["missed_rate"] = out["missed"] / out["n_reference"]

    flag_cols = [f"flag_{c}" for c in COUNT_COLUMNS]
    if set(flag_cols) <= set(ok.columns):
        sums = grouped[flag_cols].sum(min_count=1).reset_index()
        rates = [
            _rates({c: int(v) for c, v in zip(COUNT_COLUMNS, vals)})
            if not np.isnan(vals).any() else {}
            for vals in sums[flag_cols].to_numpy(float)
        ]
        rates = pd.DataFrame(rates, index=sums.index)
        sums["flag_precision"] = rates.get("precision")
        sums["flag_recall"] = rates.get("recall")
        out = out.merge(sums[by + ["flag_precision", "flag_recall"]], on=by, how="left")

    errors = results[results["status"] == "error"]
    if len(errors):
        n_err = errors.groupby([c for c in by if c != "filter"]).size().rename("n_errors")
        out = out.merge(n_err.reset_index(), on=[c for c in by if c != "filter"], how="left")
    out["n_errors"] = out.get("n_errors", pd.Series(0, index=out.index)).fillna(0).astype(int)
    return out.sort_values(["dataset", "accuracy"], ascending=[True, False])


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

app = typer.Typer()


def _worker(dataset: str, image_id: str, group: str, part_dir: str) -> tuple[str, int, int]:
    """Evaluates one image in a subprocess and writes its part files."""
    item = load_item(ExternalDataset(dataset), image_id, group)
    rows, sweep = evaluate_image(item)
    stem = f"{dataset}_{_safe(image_id)}"
    rows.to_csv(Path(part_dir) / f"{stem}.csv", index=False)
    sweep.to_csv(Path(part_dir) / f"{stem}_sweep.csv", index=False)
    return image_id, int((rows["status"] == "ok").sum()), int((rows["status"] == "error").sum())


def _safe(image_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", Path(image_id).stem)


def _run_dir(run_name: str) -> Path:
    return EXTERNAL_EVAL_DIR / run_name


def collect(run_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Concatenates the part files of a run and writes results.csv, sweep.csv and summary.csv."""
    parts = run_dir / "parts"
    results = pd.concat(
        [pd.read_csv(p) for p in sorted(parts.glob("*.csv")) if not p.stem.endswith("_sweep")],
        ignore_index=True,
    )
    sweep_files = [p for p in sorted(parts.glob("*_sweep.csv")) if p.stat().st_size > 1]
    sweep = pd.concat([pd.read_csv(p) for p in sweep_files], ignore_index=True)
    results.to_csv(run_dir / "results.csv", index=False)
    sweep.to_csv(run_dir / "sweep.csv", index=False)
    summarize(results).to_csv(run_dir / "summary.csv", index=False)
    return results, sweep


@app.command("select-neon")
def select_neon_cmd(
    n: int = typer.Option(30), min_trees: int = typer.Option(10), seed: int = typer.Option(0)
) -> None:
    """Writes data/external/neontree/selection.csv (one image per site first)."""
    sel = select_neon(n, min_trees, seed)
    sel.to_csv(NEON_SELECTION, index=False)
    logger.success(f"Saved {NEON_SELECTION}: {len(sel)} images from {sel['site'].nunique()} sites")


@app.command()
def run(
    run_name: str = typer.Option("full", help="Sub-directory of EXTERNAL_EVAL_DIR."),
    dataset: list[ExternalDataset] = typer.Option(list(ExternalDataset), "--dataset"),
    limit: int | None = typer.Option(None, help="Only the first N images of each dataset."),
    workers: int = typer.Option(6, help="Images evaluated in parallel."),
    overwrite: bool = typer.Option(False, help="Recompute images that already have a part file."),
) -> None:
    """Runs the whole grid; resumes from the part files of an interrupted run."""
    run_dir = _run_dir(run_name)
    parts = run_dir / "parts"
    parts.mkdir(parents=True, exist_ok=True)

    # Keep the entries of datasets run in earlier calls of the same run
    params_path = run_dir / "params.json"
    params = json.loads(params_path.read_text())["datasets"] if params_path.exists() else {}
    jobs = []
    for ds in dataset:
        items = dataset_items(ds)[:limit]
        first = load_item(ds, *items[0])
        params[ds.value] = scale_params(first.gsd_m, first.rgb.shape[:2]).model_dump(mode="json")
        for image_id, group in items:
            done = (parts / f"{ds.value}_{_safe(image_id)}.csv").exists()
            if overwrite or not done:
                jobs.append((ds.value, image_id, group, str(parts)))
    params_path.write_text(json.dumps(
        {"project_gsd_m": PROJECT_GSD_M, "datasets": params}, indent=2))
    logger.info(f"{len(jobs)} image(s) to evaluate with {workers} worker(s)")

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_worker, *job): job for job in jobs}
        for i, future in enumerate(as_completed(futures), start=1):
            job = futures[future]
            try:
                image_id, n_ok, n_err = future.result()
                logger.info(f"[{i}/{len(jobs)}] {job[0]} {image_id}: {n_ok} rows ok, {n_err} failed configs")
            except Exception:
                logger.exception(f"[{i}/{len(jobs)}] {job[0]} {job[1]} failed entirely")

    results, _ = collect(run_dir)
    logger.success(f"Saved results ({len(results)} rows) to {run_dir}")


@app.command()
def figures(
    run_name: str = typer.Option("full"),
    metric: str = typer.Option("accuracy", help="Summary column used for heatmaps and ranking."),
    stage_images: int = typer.Option(6, help="Images per dataset with stage figures."),
) -> None:
    """Aggregate figures and per-stage figures of the best configuration per dataset x algorithm."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from ..visualization import evaluation_plots as ep
    from ..visualization.crown_filter_plots import plot_flag_pr_curve
    from .flag_metrics import aggregate_confusion

    run_dir = _run_dir(run_name)
    out = run_dir / "figures"
    out.mkdir(parents=True, exist_ok=True)
    results = pd.read_csv(run_dir / "results.csv")
    summary = pd.read_csv(run_dir / "summary.csv")
    sweep = pd.read_csv(run_dir / "sweep.csv")

    def save(fig, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=130, bbox_inches="tight")
        plt.close(fig)

    for ds, s in summary.groupby("dataset"):
        for algorithm in s["algorithm"].unique():
            fig = ep.plot_metric_heatmaps(s[s["algorithm"] == algorithm], metric, FILTERS)
            fig.suptitle(f"{ds} — {algorithm} — {metric}", fontsize=12)
            save(fig, out / ds / f"heatmap_{algorithm}_{metric}.png")
        save(ep.plot_filter_comparison(s, metric, FILTERS).figure, out / ds / f"filters_{metric}.png")
        save(ep.plot_mask_vs_delineation(s).figure, out / ds / "mask_vs_delineation.png")

        sw = sweep[sweep["dataset"] == ds]
        best = s[s["filter"] == "crown_small"].head(1)
        if len(best) and len(sw):
            b = best.iloc[0]
            sel = sw[(sw["index"] == b["index"]) & (sw["method"] == b["method"])
                     & (sw["algorithm"] == b["algorithm"])]
            ax = plot_flag_pr_curve(aggregate_confusion(sel))
            ax.set_title(f"{ds}: flag de fusão, {b['index']} + {b['method']} + {b['algorithm']}")
            save(ax.figure, out / ds / "flag_pr_curve.png")

        # Stage figures: best configuration of each algorithm, with its best filter
        items = dict(dataset_items(ExternalDataset(ds)))
        for algorithm, s_algo in s.groupby("algorithm"):
            b = s_algo.sort_values(metric, ascending=False).iloc[0]
            ids = (results[(results["dataset"] == ds) & (results["status"] == "ok")]
                   ["image_id"].drop_duplicates().head(stage_images))
            for image_id in ids:
                item = load_item(ExternalDataset(ds), str(image_id), items.get(str(image_id), ""))
                params = scale_params(item.gsd_m, item.rgb.shape[:2])
                index = VegetationIndex(b["index"])
                try:
                    stages = run_stages(item.rgb, RGB_INDEX_FUNCTIONS[index](item.rgb), index,
                                        ThresholdMethod(b["method"]),
                                        SegmentationAlgorithm(algorithm), params)
                except Exception as exc:
                    logger.warning(f"{ds} {image_id}: {exc}")
                    continue
                fig = ep.plot_pipeline_stages(item, stages, b["filter"])
                save(fig, out / ds / "stages" / algorithm / f"{_safe(str(image_id))}.png")
    logger.success(f"Figures saved to {out}")


if __name__ == "__main__":
    app()
