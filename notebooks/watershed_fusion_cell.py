import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from skimage.color import label2rgb
from tqdm.auto import tqdm

from tree_detection_cv.config import FIGURES_DIR
from tree_detection_cv.data.dataset import find_paired_record, get_dataset
from tree_detection_cv.segmentation.fusion import merge_segments
from tree_detection_cv.segmentation.slic import apply_mask_rgb, normalize_rgb_percentile
from tree_detection_cv.segmentation.watershed import segment_watershed
from tree_detection_cv.types.fusion import FusionMethod
from tree_detection_cv.types.image_types import ImageTypeEnum

# Fusões comparadas (None = parâmetros do config.FUSION_PARAMS; um dict sobrescreve só as chaves dadas)
FUSIONS = {
    "boundary": (FusionMethod.BOUNDARY, None),
    "boundary σ=6": (FusionMethod.BOUNDARY, {"valley_sigma": 6.0}),
    "constrained": (FusionMethod.CONSTRAINED, None),
    "rag_threshold": (FusionMethod.RAG_THRESHOLD, None),
    "maxcov": (FusionMethod.MAXCOV, None),
}
MANIFEST_ONLY = True  # False = todas as imagens do disco, não só as do manifesto
OUT_DIR = FIGURES_DIR / "watershed_fusion_grid"
N_COLS = 4

records = list(get_dataset(ImageTypeEnum.RGB, manifest_only=MANIFEST_ONLY))
rows = []
for record in tqdm(records):
    try:
        rgb = record.load()
        ndvi = find_paired_record(record, ImageTypeEnum.NDVI).load()
        shown = rgb[..., :3] / 255.0 if rgb.dtype == np.uint8 else np.clip(rgb[..., :3], 0, 1)

        ws = segment_watershed(rgb, ndvi)  # o Watershed atual, sem mudanças
        masked = apply_mask_rgb(normalize_rgb_percentile(rgb), ws.ndvi_mask)
        runs = {"watershed (sem fusão)": ws.labels}
        times = {}
        for name, (method, params) in FUSIONS.items():
            result = merge_segments(masked, ws.labels, method, params)
            runs[name], times[name] = result.labels, result.elapsed_s

        n_panels = len(runs) + 1
        n_rows = -(-n_panels // N_COLS)
        fig, axes = plt.subplots(n_rows, N_COLS, figsize=(5 * N_COLS, 5 * n_rows), layout="constrained")
        axes = axes.ravel()
        axes[0].imshow(shown)
        axes[0].set_title("original")
        counts = {}
        for ax, (name, labels) in zip(axes[1:], runs.items()):
            counts[name] = len(np.unique(labels[labels > 0]))
            ax.imshow(label2rgb(labels, image=shown, bg_label=0, alpha=0.45))
            ax.set_title(f"{name} — {counts[name]} segmentos")
        for ax in axes[:n_panels]:
            ax.set_axis_off()
        for ax in axes[n_panels:]:
            ax.set_visible(False)

        scene = record.scene_type or "sem_cena"
        fig.suptitle(f"{record.file_name} | {scene}", fontsize=14)
        (OUT_DIR / scene).mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT_DIR / scene / f"{record.file_name}.png", dpi=80, bbox_inches="tight")
        plt.close(fig)

        rows.append({"image": record.file_name, "scene": scene, **counts,
                     **{f"tempo_s {k}": v for k, v in times.items()}})
    except Exception as error:  # uma imagem com problema não para as outras
        print(f"{record.file_name}: {error}")

summary = pd.DataFrame(rows)
summary.to_csv(OUT_DIR / "n_segments.csv", index=False)
print(f"{len(rows)}/{len(records)} imagens -> {OUT_DIR}")
summary.groupby("scene")[["watershed (sem fusão)", *FUSIONS]].mean().round(1)
