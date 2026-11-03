"""
Evaluates the project's OWN watershed pipeline on the OAM-TCD tiles, exactly as the TCC runs it:

    vegetation index -> segment_watershed (segmentation/watershed.py, with its compute_vegetation_mask,
    threshold method, min_distance and min_object_size from config.py)
    -> filter_by_protocols (postprocessing/area_filter.py, every AreaProtocol in
       DEFAULT_AREA_PROTOCOLS) -> comparison with the annotated trees

Nothing of the pipeline is re-implemented here: the script only feeds it the index raster and
scores what comes out, with the same metrics as evaluate_oamtcd (mask: pixel precision / recall /
IoU; crowns: 1:1 matching at IoU 0.4 and 0.5, segments inside "canopy" groups ignored).
Results are reported for the raw watershed ("none") and for each area protocol.

Default threshold: WATERSHED_THRESHOLD_METHOD (LOCAL, block_size 601 px in the current config.py).

Pixel parameters. The config values are in PIXELS, tuned on the drone images. On 10 cm tiles a
pixel is several times larger, so the same numbers mean other sizes on the ground:
    --drone-gsd-cm not given  -> config values used AS THEY ARE (literally the original pipeline)
    --drone-gsd-cm G          -> rescaled to keep the same size in metres:
                                 distances and local-threshold windows x (G / tile GSD),
                                 areas x (G / tile GSD)^2
Run both and report both: the first is the pipeline as written, the second the pipeline as meant.

Index. The pipeline supports NDVI (not available on RGB tiles), NGRDI and VARI; ExG is passed
the same way (segment_watershed accepts any single-band index raster).

Outputs in data/interim/pipeline_eval/ (or --out-dir): pixel.csv, instances.csv, summary.csv,
partial/ (resume), figures/ with --figures.

Usage:
    python -m tree_detection_cv.evaluation.evaluate_pipeline --groups groups.csv --figures 99
    python -m tree_detection_cv.evaluation.evaluate_pipeline --groups groups.csv --drone-gsd-cm 2.5 \\
        --out-dir data/interim/pipeline_eval_scaled
    python -m tree_detection_cv.evaluation.evaluate_pipeline --groups groups.csv --method otsu --method li
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .evaluate_oamtcd import instance_counts, load_ground_truth, pixel_counts, ratios


def _cli():
    import time

    import matplotlib

    matplotlib.use("Agg")
    from loguru import logger
    import pandas as pd
    import rasterio
    from skimage.segmentation import relabel_sequential
    import typer

    from .. import config
    from ..config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR
    from ..postprocessing.area_filter import filter_by_area
    from ..segmentation.watershed import segment_watershed
    from ..types.area_protocol import DEFAULT_AREA_PROTOCOLS
    from ..types.threshold_methods import ThresholdMethod
    from .eval_masks import compute_index

    app = typer.Typer()
    oam_dir = EXTERNAL_DATA_DIR / "oam_tcd"

    @app.command()
    def main(
        groups: Path = typer.Option(..., help="CSV with image_id,group (the tiles to evaluate)."),
        out_dir: Path = typer.Option(INTERIM_DATA_DIR / "pipeline_eval"),
        index: list[str] = typer.Option(["ngrdi", "vari", "exg"], "--index"),
        method: list[str] = typer.Option([], "--method", help="Threshold method(s). Default: WATERSHED_THRESHOLD_METHOD."),
        drone_gsd_cm: float | None = typer.Option(None, help="Drone GSD, to rescale the pixel parameters."),
        figures: int = typer.Option(0, help="Panels on the first N tiles (99 = all)."),
        overwrite: bool = typer.Option(False),
    ) -> None:
        base_params = {name: getattr(config, name) for name in
                       ("THRESHOLD_LOCAL", "THRESHOLD_NIBLACK", "THRESHOLD_SAUVOLA") if hasattr(config, name)}

        def apply_scale(scale: float) -> None:
            """Rescales the windows of the local threshold methods (block_size / window_size, odd)."""
            for name, base in base_params.items():
                fields = getattr(type(base), "model_fields", {})
                key = "block_size" if "block_size" in fields else "window_size" if "window_size" in fields else None
                if key is None:
                    continue
                n = max(3, int(round(getattr(base, key) * scale)))
                setattr(config, name, base.model_copy(update={key: n if n % 2 else n + 1}))

        g = pd.read_csv(groups)
        group_of = {int(i): str(x) for i, x in zip(g["image_id"], g["group"])}
        methods = [ThresholdMethod[m.upper()] for m in method] or [config.WATERSHED_THRESHOLD_METHOD]
        protocols = [("none", None, None)] + [
            (f"{p.name}", p.min_area, p.max_area) for p in DEFAULT_AREA_PROTOCOLS]
        logger.info(f"config: WATERSHED_MIN_DISTANCE={config.WATERSHED_MIN_DISTANCE} px, "
                    f"VEGETATION_MASK_MIN_OBJECT_SIZE={config.VEGETATION_MASK_MIN_OBJECT_SIZE} px, "
                    f"methods={[m.value for m in methods]}, protocols="
                    f"{[(n, a, b) for n, a, b in protocols[1:]]} px, drone_gsd_cm={drone_gsd_cm}")

        partial = out_dir / "partial"
        partial.mkdir(parents=True, exist_ok=True)
        pix_rows, inst_rows, ids = [], [], sorted(group_of)
        t0, n_done = time.time(), 0
        for n_img, iid in enumerate(ids, start=1):
            pf, nf = partial / f"{iid}_pixel.csv", partial / f"{iid}_instances.csv"
            if pf.exists() and nf.exists() and not overwrite:
                pix_rows += pd.read_csv(pf).to_dict("records")
                inst_rows += pd.read_csv(nf).to_dict("records")
                logger.info(f"[{n_img}/{len(ids)}] {iid}: already done, skipping")
                continue
            img = sorted((oam_dir / "images").glob(f"{iid}.*"))
            ann = oam_dir / "annotations" / f"{iid}.json"
            if not img or not ann.exists():
                logger.warning(f"{iid}: image or annotations missing; skipping")
                continue
            with rasterio.open(img[0]) as src:
                rgb = np.moveaxis(src.read([1, 2, 3]), 0, -1)
                gsd = abs(src.res[0])
            valid = rgb.sum(axis=-1) > 0
            trees, ignore, cover = load_ground_truth(ann, *rgb.shape[:2])
            group = group_of[iid]

            scale = (drone_gsd_cm / 100 / gsd) if drone_gsd_cm else 1.0
            apply_scale(scale)
            if n_img == 1:
                logger.info(f"tile GSD {gsd * 100:.1f} cm, scale {scale:.3f}: min_distance "
                            f"{max(1, int(round(config.WATERSHED_MIN_DISTANCE * scale)))} px "
                            f"({config.WATERSHED_MIN_DISTANCE * scale * gsd:.1f} m), local block "
                            f"{getattr(config.THRESHOLD_LOCAL, 'block_size', '?')} px")
            min_distance = max(1, int(round(config.WATERSHED_MIN_DISTANCE * scale)))
            min_object = config.VEGETATION_MASK_MIN_OBJECT_SIZE
            min_object = max(1, int(round(min_object * scale**2))) if min_object else min_object

            tile_pix, tile_inst = [], []
            for idx in index:
                vi = compute_index(idx, rgb)
                for m in methods:
                    t1 = time.time()
                    try:
                        res = segment_watershed(rgb, vi, threshold_method=m, min_distance=min_distance,
                                                min_object_size=min_object)
                    except ValueError as exc:  # empty mask
                        logger.warning(f"{iid} {idx}/{m.value}: {exc}")
                        continue
                    pc = pixel_counts(res.mask, cover, valid)
                    base = {"image_id": iid, "group": group, "index": idx, "threshold": m.value,
                            "method_used": res.threshold_method.value}
                    tile_pix.append(base | pc | ratios(pc["tp"], pc["fp"], pc["fn"]))
                    for name, lo, hi in protocols:
                        labels = res.labels
                        if lo is not None:
                            lo_s, hi_s = int(round(lo * scale**2)), max(int(round(hi * scale**2)), 1)
                            labels = filter_by_area(labels, lo_s, hi_s).labels
                        labels = relabel_sequential(labels)[0]
                        tile_inst.append(base | {"protocol": name} | instance_counts(labels, trees, ignore))
                    logger.info(f"    {iid}: {idx}/{m.value} done in {time.time() - t1:.1f} s "
                                f"(mask {res.mask[valid].mean():.0%}, {res.n_segments} segments)")
            pd.DataFrame(tile_pix).to_csv(pf, index=False)
            pd.DataFrame(tile_inst).to_csv(nf, index=False)
            pix_rows += tile_pix
            inst_rows += tile_inst
            n_done += 1
            logger.info(f"[{n_img}/{len(ids)}] {iid} ({group}): {int(trees.max())} trees | "
                        f"~{(time.time() - t0) / n_done * (len(ids) - n_img) / 60:.0f} min left")

        if not inst_rows:
            logger.error("Nothing evaluated.")
            raise typer.Exit(1)
        pix_df, inst_df = pd.DataFrame(pix_rows), pd.DataFrame(inst_rows)
        pix_df.to_csv(out_dir / "pixel.csv", index=False)
        inst_df.to_csv(out_dir / "instances.csv", index=False)

        def pooled(df, by):
            out = []
            for key, d in df.groupby(by):
                row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
                row["trees"] = int(d["n_trees"].sum())
                row["segments"] = int(d["n_segments"].sum())
                for t in ("04", "05"):
                    r = ratios(d[f"tp_{t}"].sum(), d[f"fp_{t}"].sum(), d[f"fn_{t}"].sum())
                    row |= {f"precision_{t}": r["precision"], f"recall_{t}": r["recall"], f"f1_{t}": r["f1"]}
                out.append(row)
            return pd.DataFrame(out)

        cfg = ["index", "threshold", "protocol"]
        summary = pd.concat([pooled(inst_df, ["group", *cfg]),
                             pooled(inst_df.assign(group="ALL"), ["group", *cfg])], ignore_index=True)
        summary.to_csv(out_dir / "summary.csv", index=False)
        pix = pd.concat([pix_df, pix_df.assign(group="ALL")]).groupby(["group", "index", "threshold"])[
            ["tp", "fp", "fn"]].sum().reset_index()
        pix = pd.concat([pix, pd.DataFrame([ratios(*r) for r in pix[["tp", "fp", "fn"]].to_numpy()])], axis=1)

        pd.set_option("display.width", 220)
        logger.info("\nMask (pooled pixels):\n" + pix[["group", "index", "threshold", "precision", "recall", "iou"]]
                    .round(3).to_string(index=False))
        logger.info("\nCrowns per area protocol (F1/precision/recall at IoU 0.5):\n"
                    + summary.sort_values(["group", "index", "threshold", "protocol"])
                    [["group", *cfg, "trees", "segments", "precision_05", "recall_05", "f1_05", "f1_04"]]
                    .round(3).to_string(index=False))
        logger.success(f"Saved pixel.csv, instances.csv and summary.csv in {out_dir}")

        if figures:
            import matplotlib.pyplot as plt
            from skimage.segmentation import find_boundaries

            fig_dir = out_dir / "figures"
            fig_dir.mkdir(exist_ok=True)
            idx, m = index[0], methods[0]
            for iid in ids[:figures]:
                img = sorted((oam_dir / "images").glob(f"{iid}.*"))
                if not img:
                    continue
                with rasterio.open(img[0]) as src:
                    rgb = np.moveaxis(src.read([1, 2, 3]), 0, -1)
                    gsd = abs(src.res[0])
                valid = rgb.sum(axis=-1) > 0
                trees, ignore, cover = load_ground_truth(oam_dir / "annotations" / f"{iid}.json", *rgb.shape[:2])
                scale = (drone_gsd_cm / 100 / gsd) if drone_gsd_cm else 1.0
                apply_scale(scale)
                try:
                    res = segment_watershed(rgb, compute_index(idx, rgb), threshold_method=m,
                                            min_distance=max(1, int(round(config.WATERSHED_MIN_DISTANCE * scale))),
                                            min_object_size=(max(1, int(round(config.VEGETATION_MASK_MIN_OBJECT_SIZE * scale**2)))
                                                             if config.VEGETATION_MASK_MIN_OBJECT_SIZE else None))
                except ValueError:
                    continue
                panels = [(rgb, f"{iid} ({group_of[iid]})")]
                for name, lo, hi in protocols[:3]:
                    labels = res.labels if lo is None else filter_by_area(
                        res.labels, int(round(lo * scale**2)), max(int(round(hi * scale**2)), 1)).labels
                    over = rgb.copy()
                    over[find_boundaries(labels)] = (255, 0, 0)
                    over[find_boundaries(trees)] = (255, 255, 0)
                    panels.append((over, f"{idx}/{m.value}, protocolo {name} (vermelho) x anotadas (amarelo)"))
                fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5.3))
                for ax, (im, title) in zip(axes, panels):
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