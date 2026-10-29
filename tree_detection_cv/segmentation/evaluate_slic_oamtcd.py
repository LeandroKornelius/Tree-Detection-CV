"""
Evaluates the SLIC pipeline of the SLIC_v23 notebook on the OAM-TCD tiles, with the same tiles,
groups and metrics as the watershed evaluation (evaluate_oamtcd / evaluate_pipeline), so the two
algorithms can be compared directly.

Pipeline (SLIC_v23, cells 1-2):

    vegetation index from the RGB (MASK_INDEX = EXG / VARI / NGRDI)
    -> mask: index stretched to [0, 1] by its 2-98 % percentiles, Otsu threshold clamped to
       [0.2, 0.6], components < 500 px removed, closing radius 0
    -> RGB stretched per band (2-98 %) and masked
    -> skimage SLIC (compactness 10, sigma 0.5, mask = vegetation)
    -> superpixel fusion: 'nenhum' | 'fronteira' | 'restrita' (v23 parameters)
    -> area protocols P1-P4

The fusion runs through the package (segmentation/fusion, merge_segments). Its 'boundary' and
'constrained' methods give the same partitions as the notebook's fusao_fronteira and
fusao_restrita (checked on synthetic scenes); only the parameter names differ.

Two masks are evaluated, so that the SLIC/watershed comparison is not confounded by the mask:
    v23        the notebook's mask (percentile stretch + clamped Otsu)
    watershed  the mask of the watershed evaluation: compute_ndvi_mask(index, OTSU,
               min_object_size=500), i.e. what evaluate_pipeline --method otsu used

Superpixel size. SLIC_N_SEGMENTS = 300 is a COUNT per image, set on the 1000 x 1000 drone tiles.
An OAM-TCD tile is 2048 x 2048 px at 10 cm, so 300 superpixels there are ~100 m^2 each. Besides
the literal count (--n-segments), the superpixel size can be fixed on the ground
(--superpixel-m2): n = vegetation area / size. Keeping the drone's size on the ground is not
possible: at 0.5-2 cm GSD the drone superpixels are 0.1-0.7 m^2, i.e. 10-70 px at 10 cm, and
skimage's masked SLIC cannot seed that many centroids (memory). n is capped at --max-segments.

Area protocols. P1-P4 are in drone PIXELS (types/area_protocol.py). They are applied as written
("P2") and, with --drone-gsd-cm, also rescaled to the same area on the ground ("P2@1cm"):
area_px_tile = area_px_drone * (drone GSD / tile GSD)^2. DJI Mavic 3 Multispectral at 20-40 m:
RGB 0.5-1.1 cm, multispectral 0.9-1.8 cm.

Metrics (as evaluate_oamtcd): mask pixel precision / recall / IoU against all tree cover;
crowns: 1:1 Hungarian matching at IoU 0.4 and 0.5, segments >= 50 % inside "canopy" groups
ignored.

Outputs in data/interim/slic_eval/ (or --out-dir): pixel.csv, instances.csv, summary.csv,
partial/ (resume per tile), figures/ with --figures.

Usage:
    python -m tree_detection_cv.segmentation.evaluate_slic_oamtcd --groups groups.csv --figures 99
    python -m tree_detection_cv.segmentation.evaluate_slic_oamtcd --groups groups.csv \\
        --mask v23 --fusion nenhum --fusion fronteira --superpixel-m2 16
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .evaluate_oamtcd import instance_counts, load_ground_truth, pixel_counts, ratios

# ── SLIC_v23 parameters (cell 1) ──────────────────────────────────────────────
OTSU_CLAMP = (0.2, 0.6)
MIN_OBJECT_PX = 500
SLIC_COMPACTNESS = 10
SLIC_SIGMA = 0.5
FUSIONS_V23 = {
    "nenhum": ("none", None),
    "fronteira": ("boundary", dict(valley_threshold=2.0, valley_sigma=3.0, color_threshold=25.0,
                                   lightness_weight=0.5, max_std_increase=None, max_area=250_000)),
    "restrita": ("constrained", dict(color_threshold=20.0, lightness_weight=1.0, max_std=None,
                                     max_std_increase=3.0, max_area=250_000)),
}


# ── SLIC_v23 mask (cell 2: normalize_band, indice_rgb, compute_otsu_mask) ─────
def normalize_band(band: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """2-98 % percentile stretch to [0, 1]. Percentiles from the valid pixels (no-data excluded)."""
    ref = band[valid] if valid is not None else band
    vmin, vmax = np.nanpercentile(ref, 2), np.nanpercentile(ref, 98)
    return np.clip((band - vmin) / (vmax - vmin + 1e-8), 0, 1).astype(np.float32)


def index_v23(rgb: np.ndarray, name: str) -> np.ndarray:
    """VARI, NGRDI ([-1, 1]) or EXG ([-1, 2]) from the raw RGB, as indice_rgb in the notebook."""
    rgb = rgb.astype(np.float32)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    name = name.upper()
    with np.errstate(divide="ignore", invalid="ignore"):
        if name == "EXG":
            total = np.where(r + g + b < 1e-6, np.nan, r + g + b)
            idx = (2 * g - r - b) / total
        else:
            den = g + r - b if name == "VARI" else g + r
            idx = np.clip((g - r) / np.where(np.abs(den) < 1e-6, np.nan, den), -1, 1)
    return np.nan_to_num(idx, nan=np.nanmedian(idx)).astype(np.float32)


def mask_v23(index_unit: np.ndarray, valid: np.ndarray, min_px: int = MIN_OBJECT_PX) -> tuple[np.ndarray, float]:
    from skimage.filters import threshold_otsu

    from .eval_masks import remove_small_components

    t = float(np.clip(threshold_otsu(index_unit[valid]), *OTSU_CLAMP))
    return remove_small_components((index_unit >= t) & valid, min_px), t


def rgb_v23(rgb: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """load_rgb: each band stretched independently to [0, 1]."""
    return np.stack([normalize_band(rgb[..., c].astype(np.float32), valid) for c in range(3)], -1)


def _cli():
    import time

    import matplotlib

    matplotlib.use("Agg")
    from loguru import logger
    import pandas as pd
    import rasterio
    from skimage.segmentation import relabel_sequential
    from skimage.segmentation import slic as skimage_slic
    import typer

    from ..config import EXTERNAL_DATA_DIR, INTERIM_DATA_DIR
    from ..features.ndvi_mask import compute_ndvi_mask
    from ..types.area_protocol import DEFAULT_AREA_PROTOCOLS
    from ..types.threshold_methods import ThresholdMethod
    from .eval_masks import compute_index
    from .filter_by_protocol import filter_by_area
    from .fusion import merge_segments

    app = typer.Typer()
    oam_dir = EXTERNAL_DATA_DIR / "oam_tcd"

    def load_tile(iid: int):
        img = sorted((oam_dir / "images").glob(f"{iid}.*"))
        ann = oam_dir / "annotations" / f"{iid}.json"
        if not img or not ann.exists():
            return None
        with rasterio.open(img[0]) as src:
            rgb = np.moveaxis(src.read([1, 2, 3]), 0, -1)
            gsd = abs(src.res[0]) or 0.1
        valid = rgb.sum(axis=-1) > 0
        trees, ignore, cover = load_ground_truth(ann, *rgb.shape[:2])
        return rgb, gsd, valid, trees, ignore, cover

    def build_masks(rgb, valid, idx, masks):
        out = {}
        if "v23" in masks:
            m, t = mask_v23(normalize_band(index_v23(rgb, idx), valid), valid)
            out["v23"] = (m, t)
        if "watershed" in masks:
            res = compute_ndvi_mask(compute_index(idx.lower(), rgb), method=ThresholdMethod.OTSU,
                                    min_object_size=MIN_OBJECT_PX)
            out["watershed"] = (res.mask & valid, float(np.asarray(res.threshold).ravel()[0]))
        return out

    def run_slic(masked, mask, n):
        return skimage_slic(masked, n_segments=n, compactness=SLIC_COMPACTNESS, sigma=SLIC_SIGMA,
                            mask=mask, start_label=1, channel_axis=-1)

    @app.command()
    def main(
        groups: Path = typer.Option(..., help="CSV with image_id,group (the tiles to evaluate)."),
        out_dir: Path = typer.Option(INTERIM_DATA_DIR / "slic_eval"),
        index: list[str] = typer.Option(["exg"], "--index", help="exg | vari | ngrdi"),
        mask: list[str] = typer.Option(["v23", "watershed"], "--mask"),
        n_segments: list[int] = typer.Option([300], "--n-segments", help="Literal SLIC counts."),
        superpixel_m2: list[float] = typer.Option([16.0, 4.0], "--superpixel-m2",
                                                  help="Superpixel size on the ground (m^2)."),
        fusion: list[str] = typer.Option(["nenhum", "fronteira", "restrita"], "--fusion"),
        drone_gsd_cm: float | None = typer.Option(1.0, help="Drone GSD for the rescaled protocols "
                                                  "(0 = only the literal ones)."),
        max_segments: int = typer.Option(6000, help="Cap on n (memory of the masked SLIC seeding)."),
        figures: int = typer.Option(0, help="Panels on the first N tiles (99 = all)."),
        overwrite: bool = typer.Option(False),
    ) -> None:
        bad = [f for f in fusion if f not in FUSIONS_V23]
        if bad:
            raise typer.BadParameter(f"unknown fusion {bad}; options: {list(FUSIONS_V23)}")
        g = pd.read_csv(groups)
        group_of = {int(i): str(x) for i, x in zip(g["image_id"], g["group"])}
        sp_configs = [(f"n{n}", "count", n) for n in n_segments] + \
                     [(f"{a:g}m2", "area", a) for a in superpixel_m2]
        logger.info(f"{len(group_of)} tiles | index {index} | masks {mask} | superpixels "
                    f"{[c[0] for c in sp_configs]} | fusions {fusion} | drone GSD {drone_gsd_cm} cm")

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
            tile = load_tile(iid)
            if tile is None:
                logger.warning(f"{iid}: image or annotations missing; skipping")
                continue
            rgb, gsd, valid, trees, ignore, cover = tile
            group = group_of[iid]
            protocols = [("none", None, None)] + [(p.name, p.min_area, p.max_area) for p in DEFAULT_AREA_PROTOCOLS]
            if drone_gsd_cm:
                s2 = (drone_gsd_cm / 100 / gsd) ** 2
                protocols += [(f"{p.name}@{drone_gsd_cm:g}cm", max(1, int(round(p.min_area * s2))),
                               max(2, int(round(p.max_area * s2)))) for p in DEFAULT_AREA_PROTOCOLS]
            if n_img == 1:
                logger.info(f"tile GSD {gsd * 100:.1f} cm; protocols (px): {protocols[1:]}")
            rgb_n = rgb_v23(rgb, valid)

            tile_pix, tile_inst = [], []
            for idx in index:
                for mname, (m, thr) in build_masks(rgb, valid, idx, mask).items():
                    pc = pixel_counts(m, cover, valid)
                    base = {"image_id": iid, "group": group, "index": idx, "mask": mname}
                    tile_pix.append(base | {"threshold": thr, "veg_pct": round(100 * m[valid].mean(), 1)}
                                    | pc | ratios(pc["tp"], pc["fp"], pc["fn"]))
                    if not m.any():
                        logger.warning(f"{iid} {idx}/{mname}: empty mask")
                        continue
                    masked = rgb_n * m[..., None]
                    for sp_name, kind, value in sp_configs:
                        n = value if kind == "count" else int(round(m.sum() * gsd**2 / value))
                        n = int(np.clip(n, 1, max_segments))
                        t1 = time.time()
                        labels = run_slic(masked, m, n)
                        t_slic = time.time() - t1
                        n_sp = int(labels.max())
                        for fname in fusion:
                            method, params = FUSIONS_V23[fname]
                            t2 = time.time()
                            fused = merge_segments(masked, labels, method, params).labels
                            t_fus = time.time() - t2
                            sp = {"superpixels": sp_name, "n_requested": n, "n_slic": n_sp,
                                  "sp_area_m2": round(m.sum() * gsd**2 / max(n_sp, 1), 2),
                                  "fusion": fname, "time_slic_s": round(t_slic, 2), "time_fusion_s": round(t_fus, 2)}
                            for pname, lo, hi in protocols:
                                lab = fused if lo is None else filter_by_area(fused, lo, hi).labels
                                lab = relabel_sequential(lab)[0]
                                tile_inst.append(base | sp | {"protocol": pname} | instance_counts(lab, trees, ignore))
                        logger.info(f"    {iid}: {idx}/{mname}/{sp_name} n={n} -> {n_sp} superpixels "
                                    f"(SLIC {t_slic:.1f} s)")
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
            for key, d in df.groupby(by, sort=False):
                row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
                row["trees"] = int(d["n_trees"].sum())
                row["segments"] = int(d["n_segments"].sum())
                row["sp_area_m2"] = round(float(d["sp_area_m2"].median()), 2)
                for t in ("04", "05"):
                    r = ratios(d[f"tp_{t}"].sum(), d[f"fp_{t}"].sum(), d[f"fn_{t}"].sum())
                    row |= {f"precision_{t}": r["precision"], f"recall_{t}": r["recall"], f"f1_{t}": r["f1"]}
                out.append(row)
            return pd.DataFrame(out)

        cfg = ["index", "mask", "superpixels", "fusion", "protocol"]
        summary = pd.concat([pooled(inst_df, ["group", *cfg]),
                             pooled(inst_df.assign(group="ALL"), ["group", *cfg])], ignore_index=True)
        summary.to_csv(out_dir / "summary.csv", index=False)
        pix = pd.concat([pix_df, pix_df.assign(group="ALL")]).groupby(["group", "index", "mask"])[
            ["tp", "fp", "fn"]].sum().reset_index()
        pix = pd.concat([pix, pd.DataFrame([ratios(*r) for r in pix[["tp", "fp", "fn"]].to_numpy()])], axis=1)

        pd.set_option("display.width", 240)
        logger.info("\nMask (pooled pixels):\n" + pix[["group", "index", "mask", "precision", "recall", "iou"]]
                    .round(3).to_string(index=False))
        best = (summary[summary["group"] == "ALL"].sort_values("f1_05", ascending=False)
                .groupby(["index", "mask", "superpixels", "fusion"], sort=False).head(1))
        logger.info("\nALL tiles — best protocol per configuration (crowns, IoU >= 0.5):\n"
                    + best[[*cfg, "sp_area_m2", "segments", "precision_05", "recall_05", "f1_05", "f1_04"]]
                    .round(3).to_string(index=False))
        logger.success(f"Saved pixel.csv, instances.csv and summary.csv in {out_dir}")

        if figures:
            import matplotlib.pyplot as plt
            from skimage.segmentation import find_boundaries

            fig_dir = out_dir / "figures"
            fig_dir.mkdir(exist_ok=True)
            idx, mname = index[0], mask[0]
            sp_name, kind, value = sp_configs[0]
            for iid in ids[:figures]:
                tile = load_tile(iid)
                if tile is None:
                    continue
                rgb, gsd, valid, trees, ignore, cover = tile
                m, _ = build_masks(rgb, valid, idx, [mname])[mname]
                if not m.any():
                    continue
                masked = rgb_v23(rgb, valid) * m[..., None]
                n = value if kind == "count" else int(np.clip(round(m.sum() * gsd**2 / value), 1, max_segments))
                labels = run_slic(masked, m, n)
                panels = [(rgb, f"{iid} ({group_of[iid]})"), (m, f"máscara {mname} ({idx})")]
                for fname in fusion[:2]:
                    method, params = FUSIONS_V23[fname]
                    lab = merge_segments(masked, labels, method, params).labels
                    over = rgb.copy()
                    over[find_boundaries(lab)] = (255, 0, 0)
                    over[find_boundaries(trees)] = (255, 255, 0)
                    panels.append((over, f"SLIC {sp_name} + {fname}: {int(lab.max())} segs (vermelho) "
                                         f"x anotadas (amarelo)"))
                fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 5.3))
                for ax, (im, title) in zip(axes, panels):
                    ax.imshow(im, cmap="Greens" if im.ndim == 2 else None)
                    ax.set_title(title, fontsize=8)
                    ax.axis("off")
                fig.tight_layout()
                fig.savefig(fig_dir / f"{iid}.png", dpi=110)
                plt.close(fig)
            logger.success(f"Figures in {fig_dir}")

    return app


if __name__ == "__main__":
    _cli()()
