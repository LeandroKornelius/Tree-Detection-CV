"""
Generic evaluation of vegetation index + threshold + watershed on any tree-crown dataset in
COCO format (polygons or RLE): Kakadu savanna (Jansen et al. 2023), OAM-TCD, or others.

Same two stages and metrics as evaluate_oamtcd (so the results are comparable):
    Stage 1 - vegetation mask vs annotated tree cover, per pixel: precision, recall, IoU
    Stage 2 - watershed segments vs annotated trees, 1:1 Hungarian matching on IoU:
              precision, recall, F1 at IoU 0.4 and 0.5; segments mostly inside "ignore"
              regions (crowd annotations or --ignore-category) are neither right nor wrong

Datasets where not every tree is annotated (Kakadu leaves out shrubs < 1.5 m and some trees
at the survey edge) inflate the false positives: precision is then a LOWER BOUND. --region hull
restricts the evaluation to the convex hull of the annotations of each image (plus a margin),
which removes the unannotated surroundings but not the unannotated shrubs inside.

Inputs:
    --coco         one or more COCO .json files, or folders with them
    --images-dir   where the images are (default: next to each json; searched recursively)
    --gsd-m        ground sampling distance, used when the image is not georeferenced in metres
                   (Kakadu ~0.02; OAM-TCD tiles carry 0.1 in their georeference)

Outputs in --out-dir: pixel.csv, instances.csv, summary.csv (same columns as evaluate_oamtcd),
figures/ with --figures N.

Usage:
    # Kakadu (all species categories are trees), 30 random tiles, annotated area only
    python -m tree_detection_cv.segmentation.evaluate_coco --coco data/external/kakadu --gsd-m 0.02 \\
        --sample 30 --region hull --out-dir data/interim/kakadu_eval --surface distance --min-distance-m 2
    # OAM-TCD per-tile annotations, "canopy" groups ignored
    python -m tree_detection_cv.segmentation.evaluate_coco --coco data/external/oam_tcd/annotations \\
        --images-dir data/external/oam_tcd/images --ignore-category canopy --groups groups.csv
    # Inspect a dataset (categories, images, annotations) without evaluating
    python -m tree_detection_cv.segmentation.evaluate_coco --coco data/external/kakadu --inspect
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from .eval_masks import GLOBAL_THRESHOLDS, RGB_INDICES, vegetation_masks
from .evaluate_idtrees import run_watershed
from .evaluate_oamtcd import decode_segmentation, instance_counts, pixel_counts, ratios

IMAGE_SUFFIXES = (".tif", ".tiff", ".png", ".jpg", ".jpeg")


# ══════════════════════════════════════════════════════════════════════════════
# COCO loading
# ══════════════════════════════════════════════════════════════════════════════


def coco_files(paths: list[Path]) -> list[Path]:
    files = []
    for p in paths:
        files += sorted(p.rglob("*.json")) if p.is_dir() else [p]
    return files


def load_coco(paths: list[Path]) -> tuple[list[dict], dict[int, str]]:
    """
    Returns (records, categories). One record per image: file_name, json dir, width, height and
    its annotations. Image ids are made unique per json file.
    """
    records, categories = [], {}
    for k, path in enumerate(coco_files(paths)):
        data = json.loads(path.read_text())
        if not isinstance(data, dict) or "images" not in data:
            continue
        for c in data.get("categories", []):
            categories.setdefault(int(c["id"]), str(c.get("name", c["id"])))
        anns = defaultdict(list)
        single = data["images"][0]["id"] if len(data["images"]) == 1 else None
        for a in data.get("annotations", []):
            anns[a.get("image_id", single)].append(a)  # per-image files may omit image_id
            if "category_id" in a:  # files without a categories list
                categories.setdefault(int(a["category_id"]), str(a["category_id"]))
        for im in data["images"]:
            records.append({
                "key": f"{k}:{im['id']}", "image_id": im["id"], "file_name": im.get("file_name", str(im["id"])),
                "json_dir": path.parent, "width": im.get("width"), "height": im.get("height"),
                "annotations": anns.get(im["id"], []),
            })
    return records, categories


def resolve_image(record: dict, images_dir: Path | None, index: dict[str, Path]) -> Path | None:
    name = record["file_name"]
    for base in ([images_dir] if images_dir else []) + [record["json_dir"]]:
        candidate = base / name
        if candidate.exists():
            return candidate
    hit = index.get(Path(name).name) or index.get(Path(name).stem)
    if hit is None and Path(name).suffix == "":
        hit = next((index[f"{name}{s}"] for s in IMAGE_SUFFIXES if f"{name}{s}" in index), None)
    return hit


def build_ground_truth(annotations, height, width, tree_ids, ignore_ids):
    """(tree label map, ignore mask, tree-cover mask)."""
    trees = np.zeros((height, width), dtype=np.int32)
    ignore = np.zeros((height, width), dtype=bool)
    k = 0
    for ann in annotations:
        seg = ann.get("segmentation")
        cat = int(ann.get("category_id", -1))
        if not seg or (cat not in tree_ids and cat not in ignore_ids):
            continue
        m = decode_segmentation(seg, height, width)[:height, :width]
        if cat in tree_ids and not ann.get("iscrowd", 0):
            k += 1
            trees[m & (trees == 0)] = k
        else:
            ignore |= m
    ignore &= trees == 0
    return trees, ignore, (trees > 0) | ignore


def hull_region(cover: np.ndarray, margin_px: int) -> np.ndarray:
    """Convex hull of the annotated cover, dilated by margin_px; everything if nothing is annotated."""
    from scipy import ndimage as ndi
    from skimage.morphology import convex_hull_image

    if not cover.any():
        return np.zeros_like(cover)
    hull = convex_hull_image(cover)
    return ndi.binary_dilation(hull, iterations=margin_px) if margin_px > 0 else hull


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════


def _cli():
    import matplotlib

    matplotlib.use("Agg")
    from loguru import logger
    import pandas as pd
    from scipy import ndimage as ndi
    from skimage.color import rgb2gray
    import typer

    from ..config import INTERIM_DATA_DIR

    app = typer.Typer()

    def read_rgb(path: Path, gsd_default: float | None) -> tuple[np.ndarray, float]:
        """RGB uint8 and GSD in metres (from a metric georeference, else gsd_default)."""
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

    def resolve_categories(spec: list[str], categories: dict[int, str]) -> set[int]:
        by_name = {v.casefold(): k for k, v in categories.items()}
        out = set()
        for s in spec:
            if s.lstrip("-").isdigit():
                out.add(int(s))
            elif s.casefold() in by_name:
                out.add(by_name[s.casefold()])
            else:
                raise typer.BadParameter(f"Unknown category '{s}'. Known: {sorted(categories.values())}")
        return out

    def pooled(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
        rows = []
        for key, g in df.groupby(by, dropna=False):
            key = key if isinstance(key, tuple) else (key,)
            row = dict(zip(by, key)) | {"images": g["image"].nunique(), "trees": int(g["n_trees"].sum())}
            for t in ("04", "05"):
                r = ratios(g[f"tp_{t}"].sum(), g[f"fp_{t}"].sum(), g[f"fn_{t}"].sum())
                row |= {f"precision_{t}": r["precision"], f"recall_{t}": r["recall"], f"f1_{t}": r["f1"]}
            row["mean_iou_tp_05"] = g["sum_iou_tp_05"].sum() / max(g["tp_05"].sum(), 1)
            rows.append(row)
        return pd.DataFrame(rows)

    @app.command()
    def main(
        coco: list[Path] = typer.Option(..., "--coco", help="COCO json file(s) or folder(s)."),
        images_dir: Path | None = typer.Option(None, help="Image folder (default: next to the json)."),
        out_dir: Path = typer.Option(INTERIM_DATA_DIR / "coco_eval"),
        gsd_m: float | None = typer.Option(None, help="GSD in metres for images without metric georeference."),
        tree_category: list[str] = typer.Option([], "--tree-category", help="Ids or names. Default: all but ignored."),
        ignore_category: list[str] = typer.Option([], "--ignore-category", help="Ids or names treated as ignore."),
        image: list[str] = typer.Option([], "--image", help="File names (or stems) to evaluate. Repeatable."),
        sample: int = typer.Option(0, help="Evaluate N random annotated images (0 = all)."),
        seed: int = typer.Option(0),
        min_trees: int = typer.Option(1, help="Skip images with fewer annotated trees."),
        region: str = typer.Option("all", help="'all' or 'hull' (convex hull of the annotations + margin)."),
        hull_margin_m: float = typer.Option(2.0),
        groups: Path | None = typer.Option(None, help="CSV with image (file name stem) and group columns."),
        index: list[str] = typer.Option(list(RGB_INDICES), "--index", help="ngrdi, vari, exg (RGB only: no NDVI)."),
        threshold: list[str] = typer.Option(list(GLOBAL_THRESHOLDS), "--threshold", help="Global methods."),
        local_method: list[str] = typer.Option(["local"], "--local-method", help="local, sauvola, niblack ('none' = off)."),
        local_window_m: list[float] = typer.Option([10.0], "--local-window-m", help="Local window side, in metres."),
        surface: list[str] = typer.Option(["gray", "distance"], "--surface"),
        min_distance_m: list[float] = typer.Option([1.0, 2.0, 3.0], "--min-distance-m"),
        sigma: float = typer.Option(1.0),
        min_object_m2: float = typer.Option(1.0),
        figures: int = typer.Option(0),
        inspect: bool = typer.Option(False, "--inspect", help="Only describe the dataset."),
    ) -> None:
        records, categories = load_coco(coco)
        if not records:
            raise typer.BadParameter("No COCO json with 'images' found.")
        ignore_ids = resolve_categories(ignore_category, categories)
        tree_ids = resolve_categories(tree_category, categories) if tree_category else set(categories) - ignore_ids

        n_ann = sum(len(r["annotations"]) for r in records)
        logger.info(f"{len(records)} images, {n_ann} annotations, {len(categories)} categories; "
                    f"trees={sorted(categories.get(i, i) for i in tree_ids)[:10]}"
                    f"{' ...' if len(tree_ids) > 10 else ''}, ignore={sorted(categories.get(i, i) for i in ignore_ids)}")
        if inspect:
            per_cat = pd.Series([a.get("category_id") for r in records for a in r["annotations"]]).map(
                lambda c: categories.get(c, c)).value_counts()
            per_img = pd.Series([len(r["annotations"]) for r in records])
            logger.info(f"\nAnnotations per category:\n{per_cat.to_string()}\n\nAnnotations per image:\n"
                        f"{per_img.describe().round(1).to_string()}\n\nFirst file names: "
                        f"{[r['file_name'] for r in records[:5]]}")
            return

        wanted = {Path(n).stem for n in image}
        if wanted:
            records = [r for r in records if Path(r["file_name"]).stem in wanted]
        records = [r for r in records if sum(int(a.get("category_id", -1)) in tree_ids and not a.get("iscrowd", 0)
                                             for a in r["annotations"]) >= min_trees]
        if sample and sample < len(records):
            rng = np.random.default_rng(seed)
            records = [records[i] for i in sorted(rng.choice(len(records), size=sample, replace=False))]
        group_of = {}
        if groups is not None:
            g = pd.read_csv(groups)
            group_of = {Path(str(a)).stem: str(b) for a, b in zip(g.iloc[:, 0], g["group"])}

        search_roots = [images_dir] if images_dir else sorted({r["json_dir"] for r in records})
        file_index = {}
        for root in search_roots:
            for p in root.rglob("*"):
                if p.suffix.lower() in IMAGE_SUFFIXES:
                    file_index.setdefault(p.name, p)
                    file_index.setdefault(p.stem, p)
        if "ndvi" in index:
            raise typer.BadParameter("This dataset is RGB only: NDVI needs a NIR band (use evaluate_idtrees for NEON)")
        local_method = [m for m in local_method if m.lower() != "none"]

        def masks_for(rgb, valid, gsd, indices):
            yield from vegetation_masks(rgb, valid, gsd, indices, threshold, local_method, local_window_m,
                                        sigma=sigma, min_object_m2=min_object_m2, log=logger)

        logger.info(f"thresholds={threshold}, local={local_method} x {local_window_m} m")
        logger.info(f"Evaluating {len(records)} images; region={region}, indices={index}, surfaces={surface}, "
                    f"min_distance_m={min_distance_m}")

        pixel_rows, inst_rows, done = [], [], []
        for n_img, rec in enumerate(records, start=1):
            path = resolve_image(rec, images_dir, file_index)
            if path is None:
                logger.warning(f"{rec['file_name']}: image file not found; skipping")
                continue
            rgb, gsd = read_rgb(path, gsd_m)
            h, w = rgb.shape[:2]
            trees, ignore, cover = build_ground_truth(rec["annotations"], h, w, tree_ids, ignore_ids)
            valid = rgb.sum(axis=-1) > 0
            if region == "hull":
                valid &= hull_region(cover, int(round(hull_margin_m / gsd)))
                ignore |= ~valid  # segments outside the region are neither right nor wrong
            name = Path(rec["file_name"]).stem
            group = group_of.get(name, "all")
            gray = rgb2gray(rgb)
            for idx, thr, t, mask in masks_for(rgb, valid, gsd, index):
                pc = pixel_counts(mask, cover, valid)
                pixel_rows.append({"image": name, "group": group, "index": idx, "threshold": thr,
                                   "threshold_value": t, **pc, **ratios(pc["tp"], pc["fp"], pc["fn"])})
                for surf in surface:
                    for md in min_distance_m:
                        labels = run_watershed(mask, gray, surf, int(round(md / gsd)))
                        inst_rows.append({"image": name, "group": group, "index": idx, "threshold": thr,
                                          "surface": surf, "min_distance_m": md,
                                          **instance_counts(labels, trees, ignore)})
            done.append((rec, path, gsd))
            logger.info(f"[{n_img}/{len(records)}] {name} ({group}): {int(trees.max())} trees, "
                        f"gsd {gsd * 100:.1f} cm, cover {cover[valid].mean() if valid.any() else 0:.0%}")

        if not inst_rows:
            logger.error("Nothing evaluated.")
            raise typer.Exit(1)

        out_dir.mkdir(parents=True, exist_ok=True)
        pixel_df, inst_df = pd.DataFrame(pixel_rows), pd.DataFrame(inst_rows)
        pixel_df.to_csv(out_dir / "pixel.csv", index=False)
        inst_df.to_csv(out_dir / "instances.csv", index=False)

        cfg = ["index", "threshold", "surface", "min_distance_m"]
        summary = pd.concat([pooled(inst_df, ["group", *cfg]),
                             pooled(inst_df.assign(group="ALL"), ["group", *cfg])], ignore_index=True)
        pix = pd.concat([pixel_df, pixel_df.assign(group="ALL")]).groupby(["group", "index", "threshold"])[
            ["tp", "fp", "fn"]].sum().reset_index()
        pix = pd.concat([pix, pd.DataFrame([ratios(*r) for r in pix[["tp", "fp", "fn"]].to_numpy()])], axis=1)
        summary = summary.merge(pix[["group", "index", "threshold", "precision", "recall", "iou"]].rename(
            columns={"precision": "mask_precision", "recall": "mask_recall", "iou": "mask_iou"}),
            on=["group", "index", "threshold"], how="left")
        summary.to_csv(out_dir / "summary.csv", index=False)

        pd.set_option("display.width", 240)
        logger.info("\nStage 1 - vegetation mask vs annotated tree cover (pooled pixels, ALL):\n"
                    + pix[pix["group"] == "ALL"].sort_values("iou", ascending=False)
                    [["index", "threshold", "precision", "recall", "iou"]].round(3).to_string(index=False))
        show = ["group", *cfg, "trees", "precision_05", "recall_05", "f1_05", "f1_04", "mean_iou_tp_05",
                "mask_precision", "mask_recall"]
        logger.info("\nStage 2 - top 15 configurations by F1 at IoU 0.5 (ALL):\n"
                    + summary[summary["group"] == "ALL"].sort_values("f1_05", ascending=False)
                    .head(15)[show].round(3).to_string(index=False))
        logger.success(f"Saved pixel.csv, instances.csv and summary.csv in {out_dir}")

        if figures:
            import matplotlib.pyplot as plt
            from skimage.segmentation import find_boundaries

            best = summary[summary["group"] == "ALL"].sort_values("f1_05", ascending=False).iloc[0]
            fig_dir = out_dir / "figures"
            fig_dir.mkdir(exist_ok=True)
            for rec, path, gsd in done[:figures]:
                rgb, _ = read_rgb(path, gsd)
                h, w = rgb.shape[:2]
                trees, ignore, cover = build_ground_truth(rec["annotations"], h, w, tree_ids, ignore_ids)
                valid = rgb.sum(axis=-1) > 0
                if region == "hull":
                    valid &= hull_region(cover, int(round(hull_margin_m / gsd)))
                mask = next((m for i, th, _, m in masks_for(rgb, valid, gsd, [best["index"]])
                             if th == best["threshold"]), None)
                if mask is None:
                    continue
                labels = run_watershed(mask, rgb2gray(rgb), best["surface"], int(round(best["min_distance_m"] / gsd)))
                err = np.zeros(rgb.shape, dtype=np.uint8)
                err[mask & cover & valid] = (0, 160, 0)
                err[mask & ~cover & valid] = (220, 40, 40)
                err[~mask & cover & valid] = (40, 90, 220)
                over = rgb.copy()
                over[find_boundaries(labels)] = (255, 0, 0)
                over[find_boundaries(trees)] = (255, 255, 0)
                fig, axes = plt.subplots(1, 3, figsize=(15, 5.3))
                for ax, im, title in zip(axes, (rgb, err, over), (
                        Path(rec["file_name"]).stem,
                        f"máscara {best['index']}/{best['threshold']}: verde=acerto, vermelho=FP, azul=FN",
                        f"watershed {best['surface']} md={best['min_distance_m']} m (vermelho) x anotadas (amarelo)")):
                    ax.imshow(im)
                    ax.set_title(title, fontsize=8)
                    ax.axis("off")
                fig.tight_layout()
                fig.savefig(fig_dir / f"{Path(rec['file_name']).stem}.png", dpi=110)
                plt.close(fig)
            logger.success(f"Figures in {fig_dir}")

    return app


if __name__ == "__main__":
    _cli()()