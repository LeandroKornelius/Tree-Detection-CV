"""
Evaluation of vegetation index + threshold + watershed on OAM-TCD tiles (10 cm RGB, every
visible tree annotated), in two stages:

    Stage 1 - vegetation mask, per pixel, against the tree-cover mask
              (union of every "tree" and "canopy" annotation):
              precision, recall, IoU, F1 over valid pixels.

    Stage 2 - watershed segments against the individual "tree" annotations:
              segments and trees are matched 1:1 by IoU (Hungarian). With threshold T:
                TP = matched pairs with IoU >= T
                FN = trees without such a pair
                FP = segments without such a pair, EXCEPT segments lying mostly (>= 50%)
                     inside "canopy"/crowd regions: groups of trees the annotators did not
                     split, which are ignored (neither right nor wrong)
              precision, recall, F1 at T = 0.4 and 0.5, mean IoU of the TPs at 0.5.

Unlike the IDTReeS field crowns, every visible tree is annotated, so PRECISION IS MEASURED.

Factors (same grid as evaluate_idtrees, so the results are comparable):
    index      NGRDI, VARI, ExG          threshold  global skimage methods + fixed 0 (NGRDI, VARI)
    surface    gray / distance           min_distance  in metres

Black pixels (R = G = B = 0) are no-data and left out everywhere.

Inputs (from download_oam_tcd): data/external/oam_tcd/images/{id}.tif and
annotations/{id}.json. The tree-cover mask is rebuilt from the annotations, and compared
with masks/{id}.* when that file is readable, as a sanity check.

Outputs in data/interim/oamtcd_eval/:
    pixel.csv       stage 1, one row per image x index x threshold (with TP/FP/FN pixel counts)
    instances.csv   stage 2, one row per image x configuration (with TP/FP/FN counts)
    summary.csv     pooled metrics per configuration, per group and for all images
    figures/        optional panels for the best configuration (--figures)

Groups: --groups groups.csv with columns image_id,group (e.g. natural / anthropic).
Without it, the group is "cerrado" / "other" from metadata.csv when available.

Usage:
    python -m tree_detection_cv.segmentation.evaluate_oamtcd --image-id 564 --image-id 339 ...
    python -m tree_detection_cv.segmentation.evaluate_oamtcd --groups groups.csv --figures 4
    python -m tree_detection_cv.segmentation.evaluate_oamtcd --surface distance --min-distance-m 2

Each tile is saved in out_dir/partial/ as soon as it is done: if the run stops, running the same
command again resumes from the next tile (--overwrite recomputes everything).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .eval_masks import GLOBAL_THRESHOLDS, RGB_INDICES, vegetation_masks
from .evaluate_idtrees import run_watershed

TREE_ID, CANOPY_ID = 2, 1  # verified with the area check of download_oam_tcd (canopy = large)
IOU_THRESHOLDS = (0.4, 0.5)
IGNORE_SHARE = 0.5


# ══════════════════════════════════════════════════════════════════════════════
# Ground truth from COCO annotations
# ══════════════════════════════════════════════════════════════════════════════


def decode_segmentation(seg, height: int, width: int) -> np.ndarray:
    """COCO polygon list, uncompressed RLE or compressed RLE (needs pycocotools) -> bool mask."""
    if isinstance(seg, dict):
        h, w = seg.get("size", [height, width])
        counts = seg["counts"]
        if isinstance(counts, (str, bytes)):
            from pycocotools import mask as mask_utils  # compressed RLE

            return mask_utils.decode({"size": [h, w], "counts": counts}).astype(bool)
        flat = np.zeros(h * w, dtype=bool)
        pos, value = 0, False
        for run in counts:
            if value:
                flat[pos:pos + run] = True
            pos += run
            value = not value
        return flat.reshape((w, h)).T  # COCO RLE is column-major
    from PIL import Image, ImageDraw

    canvas = Image.new("1", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for poly in seg:
        if len(poly) >= 6:
            draw.polygon([float(v) for v in poly], fill=1)
    return np.array(canvas, dtype=bool)


def load_ground_truth(annotation_path: Path, height: int, width: int):
    """Returns (tree label map, ignore mask, tree-cover mask)."""
    coco = json.loads(Path(annotation_path).read_text())
    trees = np.zeros((height, width), dtype=np.int32)
    ignore = np.zeros((height, width), dtype=bool)
    k = 0
    for ann in coco.get("annotations", []):
        seg = ann.get("segmentation")
        if not seg:
            continue
        m = decode_segmentation(seg, height, width)
        if m.shape != (height, width):
            m = m[:height, :width]
        if ann.get("category_id") == TREE_ID and not ann.get("iscrowd", 0):
            k += 1
            trees[m & (trees == 0)] = k  # overlaps keep the first tree
        else:
            ignore |= m
    ignore &= trees == 0
    return trees, ignore, (trees > 0) | ignore


# ══════════════════════════════════════════════════════════════════════════════
# Metrics
# ══════════════════════════════════════════════════════════════════════════════


def pixel_counts(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray) -> dict:
    p, g = pred & valid, gt & valid
    return {"tp": int((p & g).sum()), "fp": int((p & ~g).sum()), "fn": int((~p & g).sum())}


def ratios(tp: float, fp: float, fn: float) -> dict:
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    return {
        "precision": prec,
        "recall": rec,
        "iou": tp / (tp + fp + fn) if tp + fp + fn else np.nan,
        "f1": 2 * prec * rec / (prec + rec) if prec and rec and not np.isnan(prec + rec) else 0.0,
    }


def instance_counts(labels: np.ndarray, trees: np.ndarray, ignore: np.ndarray) -> dict:
    """TP/FP/FN at each IoU threshold, 1:1 Hungarian matching, crowd/canopy regions ignored."""
    n_seg, n_tree = int(labels.max()), int(trees.max())
    seg_size = np.bincount(labels.ravel(), minlength=n_seg + 1).astype(float)
    tree_size = np.bincount(trees.ravel(), minlength=n_tree + 1).astype(float)
    sel = (trees > 0) & (labels > 0)
    inter = np.bincount(trees[sel].astype(np.int64) * (n_seg + 1) + labels[sel],
                        minlength=(n_tree + 1) * (n_seg + 1)).reshape(n_tree + 1, n_seg + 1)[1:, 1:]
    union = tree_size[1:, None] + seg_size[None, 1:] - inter
    iou = np.divide(inter, union, out=np.zeros(inter.shape), where=union > 0)

    pair_iou = np.zeros(0)
    matched_seg = np.zeros(n_seg, dtype=bool)
    if n_seg and n_tree:
        r, c = linear_sum_assignment(-iou)
        pair_iou, pair_seg = iou[r, c], c
    else:
        pair_seg = np.zeros(0, dtype=int)

    in_ignore = np.bincount(labels[ignore], minlength=n_seg + 1)[1:] / np.maximum(seg_size[1:], 1)
    out = {"n_trees": n_tree, "n_segments": n_seg,
           "n_ignored_segments": int((in_ignore >= IGNORE_SHARE).sum())}
    for t in IOU_THRESHOLDS:
        ok = pair_iou >= t
        matched_seg[:] = False
        matched_seg[pair_seg[ok]] = True
        tp = int(ok.sum())
        fp = int((~matched_seg & (in_ignore < IGNORE_SHARE)).sum())
        key = f"{int(t * 10):02d}"
        out |= {f"tp_{key}": tp, f"fp_{key}": fp, f"fn_{key}": n_tree - tp}
    ok05 = pair_iou >= 0.5
    out["sum_iou_tp_05"] = float(pair_iou[ok05].sum())
    return out


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════


def _cli():
    import matplotlib

    matplotlib.use("Agg")
    from loguru import logger
    import pandas as pd
    import rasterio
    from scipy import ndimage as ndi
    from skimage.color import rgb2gray
    import typer

    from ..config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR

    app = typer.Typer()
    oam_dir = EXTERNAL_DATA_DIR / "oam_tcd"

    def check_mask_file(image_id: int, cover: np.ndarray) -> float | None:
        files = sorted((oam_dir / "masks").glob(f"{image_id}.*"))
        if not files:
            return None
        try:
            from PIL import Image

            arr = np.array(Image.open(files[0]))
        except Exception:
            return None
        m = arr.any(axis=-1) if arr.ndim == 3 else arr > 0
        if m.shape != cover.shape:
            return None
        union = (m | cover).sum()
        return float((m & cover).sum() / union) if union else 1.0

    def pooled(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
        rows = []
        for key, g in df.groupby(by, dropna=False):
            key = key if isinstance(key, tuple) else (key,)
            row = dict(zip(by, key))
            row["images"] = g["image_id"].nunique()
            row["trees"] = int(g["n_trees"].sum())
            for t in ("04", "05"):
                r = ratios(g[f"tp_{t}"].sum(), g[f"fp_{t}"].sum(), g[f"fn_{t}"].sum())
                row |= {f"precision_{t}": r["precision"], f"recall_{t}": r["recall"], f"f1_{t}": r["f1"]}
            row["mean_iou_tp_05"] = g["sum_iou_tp_05"].sum() / max(g["tp_05"].sum(), 1)
            for col in ("mask_precision", "mask_recall", "mask_iou"):
                row[col] = None
            rows.append(row)
        return pd.DataFrame(rows)

    @app.command()
    def main(
        image_id: list[int] = typer.Option([], "--image-id", help="Tiles to evaluate (repeatable). Empty = all downloaded."),
        groups: Path | None = typer.Option(None, help="CSV with image_id,group."),
        out_dir: Path = typer.Option(INTERIM_DATA_DIR / "oamtcd_eval"),
        index: list[str] = typer.Option(list(RGB_INDICES), "--index", help="ngrdi, vari, exg (RGB only: no NDVI)."),
        threshold: list[str] = typer.Option(list(GLOBAL_THRESHOLDS), "--threshold", help="Global methods."),
        local_method: list[str] = typer.Option(["local"], "--local-method", help="local, sauvola, niblack ('none' = off)."),
        local_window_m: list[float] = typer.Option([10.0], "--local-window-m", help="Local window side, in metres."),
        surface: list[str] = typer.Option(["gray", "distance"], "--surface"),
        min_distance_m: list[float] = typer.Option([1.0, 2.0, 3.0], "--min-distance-m"),
        sigma: float = typer.Option(1.0),
        min_object_m2: float = typer.Option(1.0),
        figures: int = typer.Option(0, help="Panels on the first N tiles (99 = all)."),
        reference: str = typer.Option(
            "exg,otsu,distance,2",
            help="Configuration fixed BEFORE this test (index,threshold,surface,min_distance_m), here the "
                 "NEON winner: reported separately and used for the figures, so the headline number "
                 "is not chosen on the same tiles it is measured on.",
        ),
        overwrite: bool = typer.Option(False, help="Recompute tiles already saved in out_dir/partial."),
    ) -> None:
        import time

        ref_index, ref_thr, ref_surface, ref_md = [v.strip() for v in reference.split(",")]
        ref_md = float(ref_md)
        group_of = {}
        if groups is not None:
            group_of = {int(i): str(g) for i, g in pd.read_csv(groups)[["image_id", "group"]].itertuples(index=False)}
        # Tiles: --image-id, else the ones listed in --groups, else every downloaded tile
        ids = list(image_id) or sorted(group_of) or sorted(int(p.stem) for p in (oam_dir / "images").glob("*.tif"))
        if groups is None and (oam_dir / "metadata.csv").exists():
            meta = pd.read_csv(oam_dir / "metadata.csv")
            group_of = {int(i): ("cerrado" if str(b).casefold() == "cerrado" else "other")
                        for i, b in zip(meta["image_id"], meta["biome_name"])}
        if "ndvi" in index:
            raise typer.BadParameter("This dataset is RGB only: NDVI needs a NIR band (use evaluate_idtrees for NEON)")
        local_method = [m for m in local_method if m.lower() != "none"]

        def masks_for(rgb, valid, gsd, indices):
            yield from vegetation_masks(rgb, valid, gsd, indices, threshold, local_method, local_window_m,
                                        sigma=sigma, min_object_m2=min_object_m2, log=logger)

        logger.info(f"thresholds={threshold}, local={local_method} x {local_window_m} m")
        logger.info(f"{len(ids)} tiles; indices={index}, surfaces={surface}, min_distance_m={min_distance_m}")

        partial_dir = out_dir / "partial"
        partial_dir.mkdir(parents=True, exist_ok=True)
        pixel_rows, inst_rows = [], []
        t_start, n_computed = time.time(), 0
        for n_img, iid in enumerate(ids, start=1):
            pix_file, inst_file = partial_dir / f"{iid}_pixel.csv", partial_dir / f"{iid}_instances.csv"
            if pix_file.exists() and inst_file.exists() and not overwrite:
                pixel_rows += pd.read_csv(pix_file).to_dict("records")
                inst_rows += pd.read_csv(inst_file).to_dict("records")
                logger.info(f"[{n_img}/{len(ids)}] {iid}: already done (partial/), skipping")
                continue
            t_tile = time.time()
            tile_pix, tile_inst = [], []
            img_files = sorted((oam_dir / "images").glob(f"{iid}.*"))
            ann_file = oam_dir / "annotations" / f"{iid}.json"
            if not img_files or not ann_file.exists():
                logger.warning(f"{iid}: image or annotations missing (run download_oam_tcd download); skipping")
                continue
            with rasterio.open(img_files[0]) as src:
                rgb = np.moveaxis(src.read([1, 2, 3]), 0, -1)
                gsd = abs(src.res[0])
            valid = rgb.sum(axis=-1) > 0
            trees, ignore, cover = load_ground_truth(ann_file, *rgb.shape[:2])
            agreement = check_mask_file(iid, cover)
            if agreement is not None and agreement < 0.9:
                logger.warning(f"{iid}: COCO-derived cover vs mask file IoU = {agreement:.2f}")
            group = group_of.get(iid, "all")
            gray = rgb2gray(rgb)
            for idx, thr, t, mask in masks_for(rgb, valid, gsd, index):
                t_mask = time.time()
                pc = pixel_counts(mask, cover, valid)
                tile_pix.append({"image_id": iid, "group": group, "index": idx, "threshold": thr,
                                 "threshold_value": t, **pc, **ratios(pc["tp"], pc["fp"], pc["fn"])})
                for surf in surface:
                    for md in min_distance_m:
                        labels = run_watershed(mask, gray, surf, int(round(md / gsd)))
                        tile_inst.append({"image_id": iid, "group": group, "index": idx, "threshold": thr,
                                          "surface": surf, "min_distance_m": md,
                                          **instance_counts(labels, trees, ignore)})
                logger.info(f"    {iid}: {idx}/{thr} done in {time.time() - t_mask:.1f} s "
                            f"(mask covers {mask[valid].mean():.0%})")
            pd.DataFrame(tile_pix).to_csv(pix_file, index=False)
            pd.DataFrame(tile_inst).to_csv(inst_file, index=False)
            pixel_rows += tile_pix
            inst_rows += tile_inst
            n_computed += 1
            per_tile = (time.time() - t_start) / n_computed
            logger.info(f"[{n_img}/{len(ids)}] {iid} ({group}): {int(trees.max())} trees, "
                        f"cover {cover[valid].mean():.0%}, mask-file agreement "
                        f"{'n/a' if agreement is None else f'{agreement:.2f}'} | {time.time() - t_tile:.0f} s, "
                        f"~{per_tile * (len(ids) - n_img) / 60:.0f} min left")

        if not inst_rows:
            logger.error("Nothing evaluated.")
            raise typer.Exit(1)

        out_dir.mkdir(parents=True, exist_ok=True)
        pixel_df, inst_df = pd.DataFrame(pixel_rows), pd.DataFrame(inst_rows)
        pixel_df.to_csv(out_dir / "pixel.csv", index=False)
        inst_df.to_csv(out_dir / "instances.csv", index=False)

        # Pooled metrics (sums of TP/FP/FN over images), per group and for all
        cfg = ["index", "threshold", "surface", "min_distance_m"]
        summary = pd.concat([pooled(inst_df, ["group", *cfg]),
                             pooled(inst_df.assign(group="ALL"), ["group", *cfg])], ignore_index=True)
        pix = pd.concat([pixel_df, pixel_df.assign(group="ALL")]).groupby(["group", "index", "threshold"])[
            ["tp", "fp", "fn"]].sum().reset_index()
        pix = pd.concat([pix, pd.DataFrame([ratios(*r) for r in pix[["tp", "fp", "fn"]].to_numpy()])], axis=1)
        summary = summary.drop(columns=["mask_precision", "mask_recall", "mask_iou"]).merge(
            pix[["group", "index", "threshold", "precision", "recall", "iou"]].rename(
                columns={"precision": "mask_precision", "recall": "mask_recall", "iou": "mask_iou"}),
            on=["group", "index", "threshold"], how="left")
        summary.to_csv(out_dir / "summary.csv", index=False)

        pd.set_option("display.width", 240)
        logger.info("\nStage 1 - vegetation mask vs tree cover (pooled pixels, ALL):\n"
                    + pix[pix["group"] == "ALL"].sort_values("iou", ascending=False)
                    [["index", "threshold", "precision", "recall", "iou"]].round(3).to_string(index=False))
        show = ["group", *cfg, "trees", "precision_05", "recall_05", "f1_05", "f1_04", "mean_iou_tp_05",
                "mask_precision", "mask_recall"]
        logger.info("\nStage 2 - top 15 configurations by F1 at IoU 0.5 (ALL):\n"
                    + summary[summary["group"] == "ALL"].sort_values("f1_05", ascending=False)
                    .head(15)[show].round(3).to_string(index=False))
        is_ref = ((summary["index"] == ref_index) & (summary["threshold"] == ref_thr)
                  & (summary["surface"] == ref_surface) & (summary["min_distance_m"] == ref_md))
        if is_ref.any():
            logger.info(f"\nReference configuration fixed beforehand ({reference}), per group:\n"
                        + summary[is_ref][show].round(3).to_string(index=False))
            ref_img = inst_df[(inst_df["index"] == ref_index) & (inst_df["threshold"] == ref_thr)
                              & (inst_df["surface"] == ref_surface) & (inst_df["min_distance_m"] == ref_md)]
            per_img = pooled(ref_img, ["group", "image_id"])[["group", "image_id", "trees", "precision_05",
                                                               "recall_05", "f1_05"]]
            per_img.to_csv(out_dir / "reference_per_image.csv", index=False)
            logger.info("\nReference configuration per image:\n" + per_img.round(3).to_string(index=False))
        else:
            logger.warning(f"Reference configuration {reference} is not in the evaluated grid")
        logger.success(f"Saved pixel.csv, instances.csv and summary.csv in {out_dir}")

        if figures:
            import matplotlib.pyplot as plt
            from skimage.segmentation import find_boundaries

            best = {"index": ref_index, "threshold": ref_thr, "surface": ref_surface, "min_distance_m": ref_md}
            fig_dir = out_dir / "figures"
            fig_dir.mkdir(exist_ok=True)
            for iid in ids[:figures]:
                img_files = sorted((oam_dir / "images").glob(f"{iid}.*"))
                if not img_files:
                    continue
                with rasterio.open(img_files[0]) as src:
                    rgb = np.moveaxis(src.read([1, 2, 3]), 0, -1)
                    gsd = abs(src.res[0])
                valid = rgb.sum(axis=-1) > 0
                trees, ignore, cover = load_ground_truth(oam_dir / "annotations" / f"{iid}.json", *rgb.shape[:2])
                mask = next((m for i, th, _, m in masks_for(rgb, valid, gsd, [best["index"]])
                             if th == best["threshold"]), None)
                if mask is None:
                    continue
                labels = run_watershed(mask, rgb2gray(rgb), best["surface"], int(round(best["min_distance_m"] / gsd)))
                err = np.zeros(rgb.shape, dtype=np.uint8)
                err[mask & cover & valid] = (0, 160, 0)        # TP pixels
                err[mask & ~cover & valid] = (220, 40, 40)     # FP pixels
                err[~mask & cover & valid] = (40, 90, 220)     # FN pixels
                over = rgb.copy()
                over[find_boundaries(labels)] = (255, 0, 0)
                over[find_boundaries(trees)] = (255, 255, 0)
                fig, axes = plt.subplots(1, 3, figsize=(15, 5.3))
                for ax, im, title in zip(axes, (rgb, err, over), (
                        f"{iid} ({group_of.get(iid, 'all')})",
                        f"máscara {best['index']}/{best['threshold']}: verde=acerto, vermelho=FP, azul=FN",
                        f"watershed {best['surface']} md={best['min_distance_m']} m (vermelho) x árvores anotadas (amarelo)")):
                    ax.imshow(im)
                    ax.set_title(title, fontsize=8)
                    ax.axis("off")
                fig.tight_layout()
                fig.savefig(fig_dir / f"{iid}.png", dpi=110)
                plt.close(fig)
            logger.success(f"Figures in {fig_dir}")

    return app


if __name__ == "__main__":
    _cli()()