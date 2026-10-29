import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.color import label2rgb
from tqdm.auto import tqdm

from tree_detection_cv.config import FIGURES_DIR
from tree_detection_cv.data.dataset import find_paired_record, get_dataset
from tree_detection_cv.segmentation.watershed import segment_watershed
from tree_detection_cv.types.image_types import ImageTypeEnum

ORIGINAL = {"marker_closing_radius": 0, "marker_max_hole_area": 0, "edt_sigma": 0}
VARIANTS = {
    "atual (máscara crua)": ORIGINAL,
    "sólida (config)": {},  # valores do config.py
    "fechamento r=4": {"marker_closing_radius": 4},
    "fechamento r=12": {"marker_closing_radius": 12},
    "sem suavizar (σ=0)": {"edt_sigma": 0},
    "suavização σ=6": {"edt_sigma": 6},
}
MANIFEST_ONLY = True  # False = todas as imagens do disco, não só as do manifesto
OUT_DIR = FIGURES_DIR / "watershed_solid_grid"
N_COLS = 4

OUT_DIR.mkdir(parents=True, exist_ok=True)
records = list(get_dataset(ImageTypeEnum.RGB, manifest_only=MANIFEST_ONLY))
rows = []
for record in tqdm(records):
    try:
        rgb = record.load()
        ndvi = find_paired_record(record, ImageTypeEnum.NDVI).load()
        shown = rgb[..., :3] / 255.0 if rgb.dtype == np.uint8 else np.clip(rgb[..., :3], 0, 1)
        runs = {name: segment_watershed(rgb, ndvi, **kw) for name, kw in VARIANTS.items()}

        n_panels = len(runs) + 1
        n_rows = -(-n_panels // N_COLS)
        fig, axes = plt.subplots(n_rows, N_COLS, figsize=(5 * N_COLS, 5 * n_rows), layout="constrained")
        axes = axes.ravel()
        axes[0].imshow(shown)
        axes[0].set_title("original")
        for ax, (name, r) in zip(axes[1:], runs.items()):
            ax.imshow(label2rgb(r.labels, image=shown, bg_label=0, alpha=0.45))
            ax.set_title(f"{name} — {r.n_segments} segmentos")
        for ax in axes[:n_panels]:
            ax.set_axis_off()
        for ax in axes[n_panels:]:
            ax.set_visible(False)

        scene = record.scene_type or "sem_cena"
        fig.suptitle(f"{record.file_name} | {scene}", fontsize=14)
        (OUT_DIR / scene).mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_DIR / scene / f"{record.file_name}.png", dpi=80, bbox_inches="tight")
        plt.close(fig)

        rows.append({"image": record.file_name, "scene": scene,
                     **{name: r.n_segments for name, r in runs.items()}})
    except Exception as error:  # uma imagem com problema não para as outras
        print(f"{record.file_name}: {type(error).__name__}: {error}")

summary = pd.DataFrame(rows)
summary.to_csv(OUT_DIR / "n_segments.csv", index=False)
print(f"{len(rows)}/{len(records)} imagens -> {OUT_DIR}")
summary.groupby("scene")[list(VARIANTS)].mean().round(1)
