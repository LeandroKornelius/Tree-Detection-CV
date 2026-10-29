"""
Evaluates the two TCC pipelines -- the original watershed (segmentation/watershed.py) and the SLIC
of the SLIC_v23 notebook -- on a tree-crown dataset in COCO format. Written for the Kakadu
savanna dataset (Jansen et al. 2023; drone RGB, ~2 cm), which is close to the drone of the TCC in
both biome and scale. Works with any COCO set that evaluate_coco reads.

Pipelines (nothing re-implemented: the same functions as evaluate_pipeline / evaluate_slic_oamtcd)
    watershed  index -> segment_watershed (threshold method, min_distance, min_object_size)
               -> area protocols
    slic       index -> v23 mask -> SLIC (compactness 10, sigma 0.5) -> fusion
               ('nenhum' | 'fronteira' | 'restrita', v23 parameters) -> area protocols

Scale. The config values are in drone PIXELS. Each pipeline runs twice:
    literal    the values as written
    drone      rescaled to the same size on the ground, with --drone-gsd-cm (DJI Mavic 3M at
               20-40 m: RGB 0.5-1.1 cm, multispectral 0.9-1.8 cm; default 1.0):
               distances and local windows x s, areas x s^2, SLIC n x 1/s^2, s = drone GSD / tile GSD
At 2 cm the factor is only 0.5, so both versions are close to what the pipelines were tuned for
(on the 10 cm OAM-TCD tiles the drone-scaled SLIC was not feasible).

Partial annotation. Kakadu does not annotate every tree (shrubs < 1.5 m and some trees at the
survey edge are missing). The evaluation is restricted to the convex hull of the annotations of
each tile (+ --hull-margin-m) and segments outside it are ignored. Even so, unannotated plants
inside the hull count as false positives, so PRECISION (and F1) ARE LOWER BOUNDS. The reliable
numbers are the recall, the IoU of the matched crowns and the per-crown coverage metrics below.

Metrics
    mask      pixel precision / recall / IoU of the vegetation mask against the annotated cover
    crowns    1:1 Hungarian matching, TP at IoU >= 0.4 and 0.5 (precision, recall, F1)
              mean_iou_tp_05   IoU of the matched pairs (contour quality when a tree is found)
              best_iou_mean    mean over the annotated trees of their best IoU with any segment,
                               missed trees included (coverage, independent of the matching)
              over_seg         mean number of segments lying mostly (> 50 %) inside one tree
                               (fragmentation; ideal 1)
              under_seg        share of segments covering > 20 % of two or more trees
                               (merged crowns; ideal 0)

Tiles. Kakadu is tiled with 50 % overlap, so random tiles may share trees. --sample N picks N
tiles with at least --min-trees annotated trees (seeded). A small sample is fine for a quick
look, but the confidence interval grows; report the number of trees.

Outputs in data/interim/kakadu_eval/ (or --out-dir): pixel.csv, instances.csv, summary.csv,
figures/ with --figures N.

Usage:
    python -m tree_detection_cv.segmentation.evaluate_kakadu --coco data/external/kakadu \\
        --gsd-m 0.02 --sample 20 --figures 5
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .evaluate_coco import IMAGE_SUFFIXES, build_ground_truth, hull_region, load_coco, resolve_image
from .evaluate_oamtcd import IGNORE_SHARE, instance_counts, pixel_counts, ratios
from .evaluate_slic_oamtcd import (
    FUSIONS_V23,
    SLIC_COMPACTNESS,
    SLIC_SIGMA,
    index_v23,
    mask_v23,
    normalize_band,
    rgb_v23,
)

SLIC_N_SEGMENTS = 300  # SLIC_v23, per drone tile


def coverage_metrics(labels: np.ndarray, trees: np.ndarray, ignore: np.ndarray) -> dict:
    """best_iou_mean, over_seg and under_seg (segments >= IGNORE_SHARE inside `ignore` left out)."""
    n_seg, n_tree = int(labels.max()), int(trees.max())
    if n_tree == 0:
        return {"best_iou_mean": np.nan, "over_seg": np.nan, "under_seg": np.nan}
    seg_size = np.bincount(labels.ravel(), minlength=n_seg + 1).astype(float)
    tree_size = np.bincount(trees.ravel(), minlength=n_tree + 1).astype(float)
    sel = (trees > 0) & (labels > 0)
    inter = np.bincount(trees[sel].astype(np.int64) * (n_seg + 1) + labels[sel],
                        minlength=(n_tree + 1) * (n_seg + 1)).reshape(n_tree + 1, n_seg + 1)[1:, 1:]
    if n_seg == 0:
        return {"best_iou_mean": 0.0, "over_seg": 0.0, "under_seg": np.nan}
    union = tree_size[1:, None] + seg_size[None, 1:] - inter
    iou = np.divide(inter, union, out=np.zeros(inter.shape), where=union > 0)
    in_ignore = np.bincount(labels[ignore], minlength=n_seg + 1)[1:] / np.maximum(seg_size[1:], 1)
    counted = (in_ignore < IGNORE_SHARE) & (seg_size[1:] > 0)
    inside = inter / np.maximum(seg_size[None, 1:], 1)    # share of each segment inside each tree
    covers = inter / np.maximum(tree_size[1:, None], 1)   # share of each tree covered by each segment
    under = ((covers > 0.2).sum(axis=0) >= 2)[counted]
    return {
        "best_iou_mean": float(iou.max(axis=1).mean()),
        "over_seg": float((inside > 0.5).sum(axis=1).mean()),
        "under_seg": float(under.mean()) if under.size else np.nan,
    }


def _cli():
    import time

    import matplotlib

    matplotlib.use("Agg")
    from loguru import logger
    import pandas as pd
    from skimage.segmentation import relabel_sequential
    from skimage.segmentation import slic as skimage_slic
    import typer

    from .. import config
    from ..config import INTERIM_DATA_DIR
    from ..types.area_protocol import DEFAULT_AREA_PROTOCOLS
    from ..types.threshold_methods import ThresholdMethod
    from .eval_masks import compute_index
    from .filter_by_protocol import filter_by_area
    from .fusion import merge_segments
    from .watershed import segment_watershed

    app = typer.Typer()

    def read_rgb(path: Path, gsd_default: float | None):
        gsd = None
        if path.suffix.lower() in (".tif", ".tiff"):
            import rasterio

            with rasterio.open(path) as src:
                rgb = np.moveaxis(src.read([1, 2, 3]), 0, -1)
                if src.crs is not None and not src.crs.is_geographic and src.transform.a not in (0, 1):
                    gsd = abs(src.res[0])
        else:
            from PIL import Image

            rgb = np.array(Image.open(path).convert("RGB"))
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb / max(float(rgb.max()), 1) * 255, 0, 255).astype(np.uint8)
        gsd = gsd or gsd_default
        if gsd is None:
            raise typer.BadParameter(f"{path.name} is not georeferenced in metres; pass --gsd-m")
        return rgb, gsd

    base_local = {name: getattr(config, name) for name in
                  ("THRESHOLD_LOCAL", "THRESHOLD_NIBLACK", "THRESHOLD_SAUVOLA") if hasattr(config, name)}

    def apply_scale(s: float) -> None:
        """Local-threshold windows (block_size / window_size) x s, kept odd."""
        for name, base in base_local.items():
            fields = getattr(type(base), "model_fields", {})
            key = "block_size" if "block_size" in fields else "window_size" if "window_size" in fields else None
            if key is not None:
                n = max(3, int(round(getattr(base, key) * s)))
                setattr(config, name, base.model_copy(update={key: n if n % 2 else n + 1}))

    @app.command()
    def main(
        coco: list[Path] = typer.Option(..., "--coco", help="COCO json file(s) or folder(s)."),
        images_dir: Path | None = typer.Option(None, help="Image folder (default: next to the json)."),
        out_dir: Path = typer.Option(INTERIM_DATA_DIR / "kakadu_eval"),
        gsd_m: float | None = typer.Option(0.02, help="GSD (m) for images without a metric georeference."),
        sample: int = typer.Option(20, help="Number of random tiles (0 = all)."),
        seed: int = typer.Option(0),
        min_trees: int = typer.Option(5, help="Only tiles with at least this many annotated trees."),
        image: list[str] = typer.Option([], "--image", help="Specific tiles (file name or stem)."),
        hull_margin_m: float = typer.Option(2.0),
        index: list[str] = typer.Option(["exg"], "--index", help="exg | ngrdi | vari"),
        method: list[str] = typer.Option(["otsu", "local"], "--method", help="Watershed threshold method(s)."),
        fusion: list[str] = typer.Option(["nenhum", "fronteira", "restrita"], "--fusion"),
        drone_gsd_cm: float = typer.Option(1.0, help="Drone GSD for the 'drone' scale (0 = literal only)."),
        max_segments: int = typer.Option(6000),
        figures: int = typer.Option(0, help="Panels on the first N tiles."),
    ) -> None:
        bad = [f for f in fusion if f not in FUSIONS_V23]
        if bad:
            raise typer.BadParameter(f"unknown fusion {bad}; options: {list(FUSIONS_V23)}")
        records, categories = load_coco(coco)
        if not records:
            raise typer.BadParameter("No COCO json with 'images' found.")
        tree_ids = set(categories)
        wanted = {Path(n).stem for n in image}
        if wanted:
            records = [r for r in records if Path(r["file_name"]).stem in wanted]
        records = [r for r in records if sum(not a.get("iscrowd", 0) for a in r["annotations"]) >= min_trees]
        if sample and sample < len(records):
            rng = np.random.default_rng(seed)
            records = [records[i] for i in sorted(rng.choice(len(records), size=sample, replace=False))]
        roots = [images_dir] if images_dir else sorted({r["json_dir"] for r in records})
        file_index = {}
        for root in roots:
            for p in root.rglob("*"):
                if p.suffix.lower() in IMAGE_SUFFIXES:
                    file_index.setdefault(p.name, p)
                    file_index.setdefault(p.stem, p)
        methods = [ThresholdMethod[m.upper()] for m in method]
        scales = [("literal", None)] + ([("drone", drone_gsd_cm / 100)] if drone_gsd_cm else [])
        logger.info(f"{len(records)} tiles | categories {sorted(categories.values())[:8]} | index {index} | "
                    f"watershed {method} | fusions {fusion} | scales {[s for s, _ in scales]}")

        pix_rows, inst_rows, done = [], [], []
        t0 = time.time()
        for n_img, rec in enumerate(records, start=1):
            path = resolve_image(rec, images_dir, file_index)
            if path is None:
                logger.warning(f"{rec['file_name']}: image not found; skipping")
                continue
            rgb, gsd = read_rgb(path, gsd_m)
            h, w = rgb.shape[:2]
            trees, ignore, cover = build_ground_truth(rec["annotations"], h, w, tree_ids, set())
            valid = (rgb.sum(axis=-1) > 0) & hull_region(cover, int(round(hull_margin_m / gsd)))
            ignore |= ~valid
            name = Path(rec["file_name"]).stem
            rgb_n = rgb_v23(rgb, valid)

            def score(base, labels):
                for scale_name, lo, hi in protos:
                    lab = labels if lo is None else filter_by_area(labels, lo, hi).labels
                    lab = relabel_sequential(lab)[0]
                    inst_rows.append(base | {"protocol": scale_name}
                                     | instance_counts(lab, trees, ignore) | coverage_metrics(lab, trees, ignore))

            for scale_name, drone_gsd in scales:
                s = drone_gsd / gsd if drone_gsd else 1.0
                protos = [("none", None, None)] + [
                    (p.name, max(1, int(round(p.min_area * s * s))), max(2, int(round(p.max_area * s * s))))
                    for p in DEFAULT_AREA_PROTOCOLS]
                apply_scale(s)
                min_distance = max(1, int(round(config.WATERSHED_MIN_DISTANCE * s)))
                min_object = max(1, int(round(config.NDVI_MASK_MIN_OBJECT_SIZE * s * s)))
                if n_img == 1:
                    logger.info(f"[{scale_name}] tile {w}x{h} px at {gsd * 100:.1f} cm, factor {s:.2f}: "
                                f"min_distance {min_distance} px ({min_distance * gsd:.2f} m), min_object "
                                f"{min_object} px, protocols {protos[1:]}")
                for idx in index:
                    vi = compute_index(idx, rgb)
                    # ── watershed (original pipeline) ──
                    for m in methods:
                        try:
                            res = segment_watershed(rgb, vi, ndvi_method=m, min_distance=min_distance,
                                                    min_object_size=min_object)
                        except ValueError as exc:
                            logger.warning(f"{name} {idx}/{m.value}: {exc}")
                            continue
                        mask = res.ndvi_mask & valid
                        pc = pixel_counts(mask, cover, valid)
                        base = {"image": name, "scale": scale_name, "index": idx, "algorithm": "watershed",
                                "variant": m.value}
                        pix_rows.append(base | pc | ratios(pc["tp"], pc["fp"], pc["fn"]))
                        score(base, np.where(valid, res.labels, 0))
                    # ── SLIC v23 ──
                    mask, thr = mask_v23(normalize_band(index_v23(rgb, idx), valid), valid, min_object)
                    pc = pixel_counts(mask, cover, valid)
                    pix_rows.append({"image": name, "scale": scale_name, "index": idx, "algorithm": "slic",
                                     "variant": "v23_mask"} | pc | ratios(pc["tp"], pc["fp"], pc["fn"]))
                    if not mask.any():
                        logger.warning(f"{name} {idx}: empty v23 mask")
                        continue
                    n = int(np.clip(round(SLIC_N_SEGMENTS * (h * w / 1e6) / (s * s)), 1, max_segments))
                    masked = rgb_n * mask[..., None]
                    labels = skimage_slic(masked, n_segments=n, compactness=SLIC_COMPACTNESS, sigma=SLIC_SIGMA,
                                          mask=mask, start_label=1, channel_axis=-1)
                    for fname in fusion:
                        meth, params = FUSIONS_V23[fname]
                        fused = merge_segments(masked, labels, meth, params).labels
                        score({"image": name, "scale": scale_name, "index": idx, "algorithm": "slic",
                               "variant": f"n{n}_{fname}"}, fused)
            done.append((rec, path, gsd))
            logger.info(f"[{n_img}/{len(records)}] {name}: {int(trees.max())} trees, cover "
                        f"{cover[valid].mean() if valid.any() else 0:.0%} | {time.time() - t0:.0f} s")

        if not inst_rows:
            logger.error("Nothing evaluated.")
            raise typer.Exit(1)
        out_dir.mkdir(parents=True, exist_ok=True)
        pix_df, inst_df = pd.DataFrame(pix_rows), pd.DataFrame(inst_rows)
        # SLIC variant names carry n, which changes per tile size: pool them by fusion
        inst_df["config"] = np.where(inst_df["algorithm"] == "slic",
                                     "slic_" + inst_df["variant"].str.split("_").str[-1],
                                     "watershed_" + inst_df["variant"])
        pix_df.to_csv(out_dir / "pixel.csv", index=False)
        inst_df.to_csv(out_dir / "instances.csv", index=False)

        rows = []
        for key, d in inst_df.groupby(["scale", "index", "config", "protocol"], sort=False):
            row = dict(zip(["scale", "index", "config", "protocol"], key))
            row |= {"tiles": d["image"].nunique(), "trees": int(d["n_trees"].sum()),
                    "segments": int(d["n_segments"].sum())}
            for t in ("04", "05"):
                r = ratios(d[f"tp_{t}"].sum(), d[f"fp_{t}"].sum(), d[f"fn_{t}"].sum())
                row |= {f"precision_{t}": r["precision"], f"recall_{t}": r["recall"], f"f1_{t}": r["f1"]}
            row["mean_iou_tp_05"] = d["sum_iou_tp_05"].sum() / max(d["tp_05"].sum(), 1)
            wts = d["n_trees"].clip(lower=1)
            row["best_iou_mean"] = float(np.average(d["best_iou_mean"].fillna(0), weights=wts))
            row["over_seg"] = float(np.average(d["over_seg"].fillna(0), weights=wts))
            row["under_seg"] = float(d["under_seg"].mean())
            rows.append(row)
        summary = pd.DataFrame(rows)
        summary.to_csv(out_dir / "summary.csv", index=False)

        pix = pix_df.groupby(["scale", "index", "algorithm", "variant"])[["tp", "fp", "fn"]].sum().reset_index()
        pix = pd.concat([pix, pd.DataFrame([ratios(*r) for r in pix[["tp", "fp", "fn"]].to_numpy()])], axis=1)
        pd.set_option("display.width", 250)
        logger.info("\nMask (pooled pixels; precision is a lower bound):\n"
                    + pix[["scale", "index", "algorithm", "variant", "precision", "recall", "iou"]]
                    .round(3).to_string(index=False))
        best = summary.sort_values("recall_05", ascending=False).groupby(["scale", "index", "config"]).head(1)
        logger.info("\nCrowns — protocol with the best recall per configuration "
                    "(precision/F1 are lower bounds):\n"
                    + best[["scale", "index", "config", "protocol", "trees", "segments", "recall_05",
                            "precision_05", "f1_05", "mean_iou_tp_05", "best_iou_mean", "over_seg", "under_seg"]]
                    .sort_values(["scale", "recall_05"], ascending=[True, False]).round(3).to_string(index=False))
        logger.success(f"Saved pixel.csv, instances.csv and summary.csv in {out_dir}")

        if figures:
            import matplotlib.pyplot as plt
            from skimage.segmentation import find_boundaries

            fig_dir = out_dir / "figures"
            fig_dir.mkdir(exist_ok=True)
            idx = index[0]
            for rec, path, gsd in done[:figures]:
                rgb, gsd = read_rgb(path, gsd_m)
                h, w = rgb.shape[:2]
                trees, _, cover = build_ground_truth(rec["annotations"], h, w, tree_ids, set())
                valid = (rgb.sum(axis=-1) > 0) & hull_region(cover, int(round(hull_margin_m / gsd)))
                vi = compute_index(idx, rgb)
                apply_scale(1.0)
                panels = [(rgb, f"{Path(rec['file_name']).stem} ({int(trees.max())} árvores anotadas)")]
                try:
                    res = segment_watershed(rgb, vi, ndvi_method=methods[0])
                    panels.append((np.where(valid, res.labels, 0), f"watershed {methods[0].value} (literal)"))
                except ValueError:
                    pass
                mask, _ = mask_v23(normalize_band(index_v23(rgb, idx), valid), valid)
                if mask.any():
                    masked = rgb_v23(rgb, valid) * mask[..., None]
                    n = int(np.clip(round(SLIC_N_SEGMENTS * (h * w / 1e6)), 1, max_segments))
                    lab = skimage_slic(masked, n_segments=n, compactness=SLIC_COMPACTNESS, sigma=SLIC_SIGMA,
                                       mask=mask, start_label=1, channel_axis=-1)
                    meth, params = FUSIONS_V23[fusion[-1] if "fronteira" not in fusion else "fronteira"]
                    panels.append((merge_segments(masked, lab, meth, params).labels,
                                   f"SLIC n{n} + {'fronteira' if 'fronteira' in fusion else fusion[-1]} (literal)"))
                fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5.3))
                for k, (ax, (im, title)) in enumerate(zip(np.atleast_1d(axes), panels)):
                    over = rgb.copy()
                    if k:
                        over[find_boundaries(im)] = (255, 0, 0)
                    over[find_boundaries(trees)] = (255, 255, 0)
                    over[~valid] = over[~valid] // 3
                    ax.imshow(over)
                    ax.set_title(title + ("" if k == 0 else "\nvermelho = segmentos, amarelo = anotadas"), fontsize=8)
                    ax.axis("off")
                fig.tight_layout()
                fig.savefig(fig_dir / f"{Path(rec['file_name']).stem}.png", dpi=110)
                plt.close(fig)
            logger.success(f"Figures in {fig_dir}")

    return app


if __name__ == "__main__":
    _cli()()
