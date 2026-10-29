"""Overlay RGB x NDVI mask, before/after the estimated shift, + share of raw 0/255 pixels."""
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries
from tree_detection_cv.data.diagnose import registration_shift
from tree_detection_cv.experiments.samples import samples_from_dataset
from tree_detection_cv.features.vegetation_mask import compute_vegetation_mask
from tree_detection_cv.features.vegetation_index import compute_ngrdi
from tree_detection_cv.types.mask_config import MaskConfig
from tree_detection_cv.types.vegetation_index import VegetationIndex as VI
from tree_detection_cv.features.vegetation_index import compute_exg, compute_ngrdi
OUT = Path("data/interim/diagnose/registration"); OUT.mkdir(parents=True, exist_ok=True)
SHOW = {"processed-DJI_20240828142341_0153", "processed-DJI_20240828142406_0163",
        "processed-DJI_20250128105551_0062", "processed-DJI_20250127100847_0131"}
for s in samples_from_dataset():
    raw_ndvi, raw_ndre = s.load_raster(VI.NDVI), s.load_raster(VI.NDRE)
    z = lambda a, v: 100 * float((np.squeeze(a) == v).mean())
    rgb, ndvi = s.load_rgb(), s.vegetation_index(VI.NDVI)
    dy, dx = registration_shift(rgb, ndvi)
    # second, independent proxy: NGRDI instead of ExG
    a = np.nan_to_num(compute_ngrdi(rgb)); b = ndvi
    from skimage.registration import phase_cross_correlation
    sh2 = phase_cross_correlation((a - a.mean()) / a.std(), (b - b.mean()) / b.std(),
                                  upsample_factor=10, normalization=None)[0]
    print(f"{s.id:<36} {s.scene_type:<13} shift ExG=({dy:+.1f},{dx:+.1f}) NGRDI=({sh2[0]:+.1f},{sh2[1]:+.1f}) | "
          f"NDVI 0: {z(raw_ndvi,0):.2f}%  255: {z(raw_ndvi,255):.2f}% | NDRE 0: {z(raw_ndre,0):.2f}%  255: {z(raw_ndre,255):.2f}%")
    def corr(u, v):
        u = np.nan_to_num(u); v = np.nan_to_num(v)
        return float(np.corrcoef(u.ravel(), v.ravel())[0, 1])
    exg = np.nan_to_num(compute_exg(rgb))
    shifted = ndi.shift(ndvi, (dy, dx), order=1, mode="nearest")
    c0, c1 = corr(exg, ndvi), corr(exg, shifted)
    print(f"    corr(ExG, NDVI): as is {c0:.3f} -> shifted {c1:.3f}  ({c1 - c0:+.3f})")
    if s.id in SHOW:
        cfg = MaskConfig()
        m0 = compute_vegetation_mask(ndvi, cfg).mask
        m1 = compute_vegetation_mask(shifted, cfg).mask
        h, w = m0.shape
        crops = [(h // 2 - 125, w // 2 - 125), (h // 4 - 125, 3 * w // 4 - 125)]
        fig, ax = plt.subplots(2, 2, figsize=(12, 12))
        for r, (y, x) in enumerate(crops):
            sl = (slice(y, y + 250), slice(x, x + 250))
            img = rgb[sl].copy()
            img[find_boundaries(m0[sl])] = (255, 0, 0)        # vermelho = como está
            img[find_boundaries(m1[sl])] = (0, 255, 255)      # ciano = deslocado
            ax[r, 0].imshow(img); ax[r, 0].set_title(f"crop {r+1}: red = as is, cyan = shifted")
            ax[r, 1].imshow(ndvi[sl], cmap="RdYlGn"); ax[r, 1].set_title("NDVI (as is)")
            for a in ax[r]: a.axis("off")
        fig.suptitle(f"{s.id} — corr ExG/NDVI {c0:.3f} -> {c1:.3f}")
        fig.savefig(OUT / f"{s.id}_zoom.png", dpi=110, bbox_inches="tight"); plt.close(fig)
print(f"figures in {OUT}")