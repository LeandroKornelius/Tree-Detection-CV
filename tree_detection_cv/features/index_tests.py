"""
Vegetation-index and index-fusion tests (exploratory, no ground truth).

For every manifest image:

    1. Indices      NDVI, NDRE (if available), NGRDI, VARI, ExG, OSAVI (only if raw NIR and
                    RED bands exist in the dataset; the drone NDVI raster cannot be inverted).
    2. Per index    Otsu threshold, Otsu effectiveness (eta), Fisher separability, vegetation
                    fraction, IoU against the NDVI mask (pseudo-reference: NIR is the most
                    physically reliable vegetation signal available).
    3. Agreement    Spearman correlation between indices, share of variance explained by the
                    first principal component (close to 1 = indices are redundant).
    4. Fusions      Two families, so the "no NIR" case can be measured against NDVI:
                      all : every available index (includes NDVI -> IoU vs NDVI is circular)
                      rgb : NGRDI, VARI, ExG only
                    Methods: AND, majority vote, OR, mean of z-scores + Otsu, first principal
                    component + Otsu, k-means (3 clusters, rgb family adds a texture channel).
                    Extra: NDVI AND NGRDI, 3-class multi-Otsu on NDVI.

Outputs in data/interim/index_tests/:
    figures/{image}_indices.png   RGB, each index, each Otsu mask, vote map
    figures/{image}_fusion.png    every fusion method
    metrics.csv                   one row per image x method
    correlations.csv              one row per image x index pair
    pca.csv                       PC1 explained variance per image and family

Usage:
    python -m tree_detection_cv.features.index_tests
    python -m tree_detection_cv.features.index_tests --max-images 3 --sigma 0
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import rankdata
from skimage.filters import threshold_multiotsu, threshold_otsu
from skimage.transform import resize

OSAVI_Y = 0.16
_MIN_DENOMINATOR = 1.0  # in 0-255 digital numbers
RGB_INDICES = ("ngrdi", "vari", "exg")


# ══════════════════════════════════════════════════════════════════════════════
# Rasters and indices
# ══════════════════════════════════════════════════════════════════════════════


def _single_band(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a)
    while a.ndim > 2 and a.shape[-1] == 1:
        a = a[..., 0]
    while a.ndim > 2 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 2:
        raise ValueError(f"Expected a single-band raster, got shape {a.shape}")
    return a


def index_raster_to_float(a: np.ndarray) -> np.ndarray:
    """Drone index raster (NDVI/NDRE) to float: uint8 [0, 255] is mapped linearly to [-1, 1]."""
    a = _single_band(a)
    out = (a.astype(np.float32) / 255.0) * 2.0 - 1.0 if a.dtype == np.uint8 else a.astype(np.float32)
    if np.isnan(out).any():
        out = np.where(np.isnan(out), np.nanmedian(out), out)
    return out


def band_to_unit(a: np.ndarray) -> np.ndarray:
    """Raw band to [0, 1] by its dtype range. Only a proxy for reflectance (no calibration info)."""
    a = _single_band(a)
    if np.issubdtype(a.dtype, np.integer):
        return a.astype(np.float32) / np.iinfo(a.dtype).max
    return a.astype(np.float32)


def to_shape(a: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if a.shape == shape:
        return a
    return resize(a, shape, order=1, preserve_range=True, anti_aliasing=True).astype(np.float32)


def rgb_channels(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rgb = np.asarray(rgb)
    if rgb.ndim == 4 and rgb.shape[0] == 1:
        rgb = rgb[0]
    if rgb.ndim != 3 or rgb.shape[-1] < 3:
        raise ValueError(f"Expected an RGB image, got shape {rgb.shape}")
    f = rgb[..., :3].astype(np.float32)
    if np.issubdtype(rgb.dtype, np.floating) and f.max() <= 1.0:
        f *= 255.0
    return f[..., 0], f[..., 1], f[..., 2]


def _safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.zeros_like(num, dtype=np.float32)
    np.divide(num, den, out=out, where=np.abs(den) >= _MIN_DENOMINATOR)
    return np.clip(out, -1.0, 1.0)


def ngrdi(r, g, b):
    """(G - R) / (G + R), Tucker (1979)."""
    return _safe_ratio(g - r, g + r)


def vari(r, g, b):
    """(G - R) / (G + R - B), Gitelson et al. (2002). Undefined pixels -> 0, clipped to [-1, 1]."""
    return _safe_ratio(g - r, g + r - b)


def exg(r, g, b):
    """2g - r - b on chromatic coordinates, Woebbecke et al. (1995)."""
    total = r + g + b
    safe = np.where(total > 0, total, 1.0)
    rn, gn, bn = r / safe, g / safe, b / safe
    return np.where(total > 0, 2 * gn - rn - bn, 0.0).astype(np.float32)


def osavi(nir, red):
    """(NIR - R) / (NIR + R + 0.16), Rondeaux et al. (1996). Expects reflectance in [0, 1]."""
    return ((nir - red) / (nir + red + OSAVI_Y)).astype(np.float32)


# ══════════════════════════════════════════════════════════════════════════════
# Thresholding, agreement and fusion
# ══════════════════════════════════════════════════════════════════════════════


def otsu_stats(v: np.ndarray) -> dict:
    """
    Otsu threshold plus two separability measures of the resulting split:
        eta    = between-class variance / total variance (0..1)
        fisher = (m1 - m0)^2 / (var1 + var0), scale invariant -> comparable across indices
    """
    t = float(threshold_otsu(v))
    mask = v > t
    w1 = mask.mean()
    if w1 in (0.0, 1.0):
        return {"threshold": t, "mask": mask, "eta": 0.0, "fisher": 0.0}
    hi, lo = v[mask], v[~mask]
    m1, m0 = hi.mean(), lo.mean()
    eta = float(w1 * (1 - w1) * (m1 - m0) ** 2 / (v.var() + 1e-12))
    fisher = float((m1 - m0) ** 2 / (hi.var() + lo.var() + 1e-12))
    return {"threshold": t, "mask": mask, "eta": eta, "fisher": fisher}


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def zscore(v: np.ndarray) -> np.ndarray:
    return ((v - v.mean()) / (v.std() + 1e-12)).astype(np.float32)


def local_std(gray: np.ndarray, window: int) -> np.ndarray:
    m = ndi.uniform_filter(gray, window)
    m2 = ndi.uniform_filter(gray * gray, window)
    return np.sqrt(np.clip(m2 - m * m, 0, None)).astype(np.float32)


def pca_first_component(stack: np.ndarray, sample_idx: np.ndarray) -> tuple[np.ndarray, float]:
    """PC1 of a (H, W, k) z-scored stack, sign aligned with the mean of the channels."""
    flat = stack.reshape(-1, stack.shape[-1])
    x = flat[sample_idx] - flat[sample_idx].mean(axis=0)
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    pc = (flat @ vt[0]).reshape(stack.shape[:2])
    if np.corrcoef(pc.ravel()[sample_idx], stack.mean(-1).ravel()[sample_idx])[0, 1] < 0:
        pc = -pc
    return pc.astype(np.float32), float(s[0] ** 2 / (s ** 2).sum())


def kmeans(x: np.ndarray, k: int, seed: int, n_iter: int = 50) -> np.ndarray:
    """Plain Lloyd's k-means with k-means++ init (deterministic, no sklearn needed). Returns centroids."""
    rng = np.random.default_rng(seed)
    centroids = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        d2 = np.min([((x - c) ** 2).sum(1) for c in centroids], axis=0)
        centroids.append(x[rng.choice(len(x), p=d2 / d2.sum())])
    c = np.array(centroids)
    for _ in range(n_iter):
        labels = np.argmin(((x[:, None, :] - c[None]) ** 2).sum(-1), axis=1)
        new = np.array([x[labels == j].mean(0) if (labels == j).any() else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return c


def kmeans_classes(stack: np.ndarray, sample_idx: np.ndarray, k: int, n_index_channels: int,
                   seed: int) -> np.ndarray:
    """
    Clusters a (H, W, c) stack. Classes are ordered 0..k-1 by the mean of the first
    `n_index_channels` (vegetation indices) of each centroid, so 0 = least vegetation.
    """
    flat = stack.reshape(-1, stack.shape[-1])
    c = kmeans(flat[sample_idx], k, seed)
    labels = np.argmin(np.stack([((flat - cj) ** 2).sum(1) for cj in c], axis=1), axis=1)
    order = np.argsort(c[:, :n_index_channels].mean(1))
    rank = np.empty(k, dtype=int)
    rank[order] = np.arange(k)
    return rank[labels].reshape(stack.shape[:2])


def spearman_matrix(indices: dict[str, np.ndarray], sample_idx: np.ndarray) -> dict[tuple[str, str], float]:
    names = list(indices)
    ranks = np.stack([rankdata(indices[n].ravel()[sample_idx]) for n in names], axis=1)
    corr = np.corrcoef(ranks, rowvar=False)
    return {(names[i], names[j]): float(corr[i, j])
            for i in range(len(names)) for j in range(i + 1, len(names))}


def run_fusions(indices: dict[str, np.ndarray], masks: dict[str, np.ndarray], gray: np.ndarray,
                sample_idx: np.ndarray, texture_window: int, seed: int) -> tuple[dict, dict, dict]:
    """
    Returns (binary masks {name: (family, mask)}, class maps {name: map}, pc1 explained {family: v}).
    """
    families = {"all": list(indices), "rgb": [n for n in RGB_INDICES if n in indices]}
    out, class_maps, pc1 = {}, {}, {}

    for family, names in families.items():
        votes = np.sum([masks[n] for n in names], axis=0)
        n = len(names)
        out[f"and_{family}"] = (family, votes == n)
        out[f"majority_{family}"] = (family, votes > n / 2)
        out[f"or_{family}"] = (family, votes >= 1)
        class_maps[f"votes_{family}"] = votes

        stack = np.stack([zscore(indices[name]) for name in names], axis=-1)
        out[f"zmean_{family}"] = (family, otsu_stats(stack.mean(-1))["mask"])
        pc, explained = pca_first_component(stack, sample_idx)
        out[f"pca_{family}"] = (family, otsu_stats(pc)["mask"])
        pc1[family] = explained

        km_stack, km_name = stack, f"kmeans_{family}"
        if family == "rgb":  # texture is the only non-spectral cue available without NIR
            km_stack = np.concatenate([stack, zscore(local_std(gray, texture_window))[..., None]], axis=-1)
            km_name = "kmeans_rgb_tex"
        classes = kmeans_classes(km_stack, sample_idx, k=3, n_index_channels=len(names), seed=seed)
        class_maps[km_name] = classes
        out[km_name] = (family, classes > 0)

    if "ndvi" in indices and "ngrdi" in indices:
        out["ndvi_and_ngrdi"] = ("pair", masks["ndvi"] & masks["ngrdi"])

    if "ndvi" in indices:
        try:
            t = threshold_multiotsu(indices["ndvi"], classes=3)
            class_maps["multiotsu_ndvi"] = np.digitize(indices["ndvi"], bins=t)
            out["multiotsu_ndvi"] = ("multiotsu", indices["ndvi"] > t[0])
        except ValueError:
            pass

    return out, class_maps, pc1


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════


def _cli():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from loguru import logger
    from skimage.color import rgb2gray
    import typer

    from ..config import INTERIM_DATA_DIR
    from ..data.dataset import find_paired_record, get_dataset
    from ..types.image_types import ImageTypeEnum, strip_image_type_suffix

    app = typer.Typer()

    def load_optional(record, member_name: str):
        member = getattr(ImageTypeEnum, member_name, None)
        if member is None:
            return None
        try:
            return find_paired_record(record, member).load()
        except FileNotFoundError:
            return None

    def show(ax, img, title, **kw):
        ax.imshow(img, **kw)
        ax.set_title(title, fontsize=8)
        ax.axis("off")

    @app.command()
    def main(
        out_dir: Path = typer.Option(INTERIM_DATA_DIR / "index_tests"),
        sigma: float = typer.Option(1.0, help="Gaussian smoothing applied equally to every index (0 = none)."),
        max_images: int = typer.Option(0, help="Process only the first N images (0 = all)."),
        sample_size: int = typer.Option(50_000, help="Pixels sampled for correlation, PCA and k-means."),
        texture_window: int = typer.Option(15, help="Window (px) of the local-std texture channel."),
        seed: int = typer.Option(0),
    ) -> None:
        fig_dir = out_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"Image types in the dataset: {[m.name for m in ImageTypeEnum]}")

        metric_rows, corr_rows, pca_rows = [], [], []
        warned_osavi = False
        records = list(get_dataset(image_type=ImageTypeEnum.RGB))
        if max_images:
            records = records[:max_images]

        for record in records:
            stem = strip_image_type_suffix(record.file_name)
            scene = getattr(record, "scene_type", None)
            rgb = np.asarray(record.load())
            r, g, b = rgb_channels(rgb)
            shape = r.shape
            gray = rgb2gray(rgb[..., :3]).astype(np.float32)

            indices: dict[str, np.ndarray] = {}
            indices["ndvi"] = to_shape(index_raster_to_float(find_paired_record(record, ImageTypeEnum.NDVI).load()), shape)
            ndre = load_optional(record, "NDRE")
            if ndre is not None:
                indices["ndre"] = to_shape(index_raster_to_float(ndre), shape)
            indices["ngrdi"] = ngrdi(r, g, b)
            indices["vari"] = vari(r, g, b)
            indices["exg"] = exg(r, g, b)
            nir, red = load_optional(record, "NIR"), load_optional(record, "RED")
            if nir is not None and red is not None:
                indices["osavi"] = osavi(to_shape(band_to_unit(nir), shape), to_shape(band_to_unit(red), shape))
            elif not warned_osavi:
                logger.warning("No raw NIR and RED bands found: OSAVI skipped (it cannot be derived from NDVI).")
                warned_osavi = True

            if sigma > 0:
                indices = {k: ndi.gaussian_filter(v, sigma) for k, v in indices.items()}

            rng = np.random.default_rng(seed)
            sample_idx = rng.choice(r.size, size=min(sample_size, r.size), replace=False)

            # Single indices
            stats = {name: otsu_stats(v) for name, v in indices.items()}
            masks = {name: s["mask"] for name, s in stats.items()}
            ref = masks["ndvi"]
            for name, s in stats.items():
                metric_rows.append({"image": stem, "scene_type": scene, "family": "index", "method": name,
                                    "threshold": s["threshold"], "eta": s["eta"], "fisher": s["fisher"],
                                    "vegetation_fraction": float(s["mask"].mean()),
                                    "iou_vs_ndvi": iou(s["mask"], ref)})

            # Agreement
            for (a, c), rho in spearman_matrix(indices, sample_idx).items():
                corr_rows.append({"image": stem, "scene_type": scene, "pair": f"{a}-{c}", "spearman": rho})

            # Fusions
            fused, class_maps, pc1 = run_fusions(indices, masks, gray, sample_idx, texture_window, seed)
            for family, explained in pc1.items():
                pca_rows.append({"image": stem, "scene_type": scene, "family": family, "pc1_explained": explained})
            for name, (family, mask) in fused.items():
                metric_rows.append({"image": stem, "scene_type": scene, "family": family, "method": name,
                                    "threshold": np.nan, "eta": np.nan, "fisher": np.nan,
                                    "vegetation_fraction": float(mask.mean()), "iou_vs_ndvi": iou(mask, ref)})

            # Figure 1: indices and their Otsu masks
            names = list(indices)
            fig, axes = plt.subplots(2, len(names) + 1, figsize=(3.1 * (len(names) + 1), 7.4), facecolor="0.85")
            show(axes[0, 0], rgb[..., :3], "RGB")
            n_all = len(names)
            show(axes[1, 0], class_maps["votes_all"], f"votos (0-{n_all} índices)", cmap="viridis", vmin=0, vmax=n_all)
            for col, name in enumerate(names, start=1):
                lo, hi = np.percentile(indices[name], [2, 98])
                show(axes[0, col], indices[name], name.upper(), cmap="RdYlGn", vmin=lo, vmax=hi)
                s = stats[name]
                show(axes[1, col], masks[name], f"Otsu t={s['threshold']:.3f}\nIoU/NDVI={iou(masks[name], ref):.2f}",
                     cmap="gray", vmin=0, vmax=1)
            fig.suptitle(f"{stem} ({scene}) — índices", fontsize=10)
            fig.tight_layout(h_pad=2.5)
            fig.savefig(fig_dir / f"{stem}_indices.png", dpi=100, facecolor=fig.get_facecolor())
            plt.close(fig)

            # Figure 2: fusions (row 1 = all indices, row 2 = RGB only)
            rows = [
                ["and_all", "majority_all", "or_all", "zmean_all", "pca_all", "kmeans_all", "multiotsu_ndvi"],
                ["and_rgb", "majority_rgb", "or_rgb", "zmean_rgb", "pca_rgb", "kmeans_rgb_tex", "ndvi_and_ngrdi"],
            ]
            fig, axes = plt.subplots(2, 7, figsize=(3.1 * 7, 7.6), facecolor="0.85")
            for i, row in enumerate(rows):
                for j, name in enumerate(row):
                    ax = axes[i, j]
                    if name in class_maps:
                        show(ax, class_maps[name], f"{name} (3 classes)\nbin IoU/NDVI={iou(fused[name][1], ref):.2f}",
                             cmap="viridis", vmin=0, vmax=2)
                    elif name in fused:
                        show(ax, fused[name][1], f"{name}\nIoU/NDVI={iou(fused[name][1], ref):.2f}",
                             cmap="gray", vmin=0, vmax=1)
                    else:
                        ax.axis("off")
            fig.suptitle(f"{stem} ({scene}) — fusões (linha 1: todos os índices; linha 2: só RGB)", fontsize=10)
            fig.tight_layout(h_pad=2.5)
            fig.savefig(fig_dir / f"{stem}_fusion.png", dpi=100, facecolor=fig.get_facecolor())
            plt.close(fig)
            logger.info(f"{stem}: done")

        metrics = pd.DataFrame(metric_rows)
        corr = pd.DataFrame(corr_rows)
        pca = pd.DataFrame(pca_rows)
        metrics.to_csv(out_dir / "metrics.csv", index=False)
        corr.to_csv(out_dir / "correlations.csv", index=False)
        pca.to_csv(out_dir / "pca.csv", index=False)

        pd.set_option("display.width", 200)
        no_circular = metrics[metrics.family.isin(["index", "rgb", "pair", "multiotsu"])]
        logger.info("\nMean IoU against the NDVI mask (rgb family = no NIR):\n"
                    + no_circular.pivot_table(index="method", columns="scene_type", values="iou_vs_ndvi",
                                              aggfunc="mean").round(3).to_string())
        logger.info("\nMean vegetation fraction:\n"
                    + metrics.pivot_table(index="method", columns="scene_type", values="vegetation_fraction",
                                          aggfunc="mean").round(3).to_string())
        logger.info("\nMean Spearman correlation between indices:\n"
                    + corr.groupby("pair").spearman.mean().round(3).to_string())
        logger.info("\nMean variance explained by PC1 (close to 1 = redundant indices):\n"
                    + pca.groupby("family").pc1_explained.mean().round(3).to_string())
        best = metrics[metrics.family == "index"].sort_values("fisher").groupby("image").tail(1)
        logger.info("\nIndex with the highest Fisher separability (number of images):\n"
                    + best.method.value_counts().to_string())
        logger.success(f"Saved CSVs and figures in {out_dir}")

    return app


if __name__ == "__main__":
    _cli()()
