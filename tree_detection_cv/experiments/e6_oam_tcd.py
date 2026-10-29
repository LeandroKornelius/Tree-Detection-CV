"""
E6 — external evaluation on OAM-TCD tiles, WITH ground truth (Veitch-Michaelis et al., 2024).

The OAM-TCD tiles are RGB only (10 cm/px, 2048 x 2048) with hand-drawn crown polygons. They answer
the questions the Cerrado images could not, because there the reference was missing:

    E6a  Vegetation mask: which RGB index/threshold matches the annotated tree cover (tree +
         canopy polygons)? Is the fallback chosen in E1b (VARI/Li) among the best?
    E6b  Segmentation: scale x fusion grid, scored against the individual crowns (F1 at IoU >= 0.5,
         best IoU per crown). Segments lying mostly (> 50%) in "canopy" groups are ignored: those
         crowns have no individual outline. The pipeline calibrated on the Cerrado images
         (config.py, with the RGB fallback mask) is scored as is ("transfer").
    E6c  Validity of the GT-free measures on REAL imagery: within-tile Spearman (and partial given
         the segment count) between each measure and the true F1 / best IoU, across the E6b
         configurations. This is E0b with real crowns instead of synthetic ones.

Calibration/test: one third of the tiles of each ecoregion (deterministic, by id) choose; every
reported number comes from the rest. Nothing of E1-E5 is re-tuned on these tiles except in the
calibration part of E6, and the transfer configuration is never tuned.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..config import EXTERNAL_DATA_DIR
from ..data.oam_tcd import tile_reference, tile_samples
from ..evaluation.reference import evaluate_against_masks
from ..evaluation.unsupervised import global_score, mask_iou
from ..types.fusion import FusionMethod
from ..types.mask_config import MaskConfig
from ..types.slic_params import SlicInput, SlicParams
from ..types.threshold_methods import ThresholdMethod
from ..types.vegetation_index import VegetationIndex
from .common import EXPERIMENTS_DIR, CACHE_DIR, Context, mean_rank, numeric_summary, test_comparison
from .cache import StageCache
from .config import FusionConfig, PipelineConfig
from .e0_synthetic import EXPECTED_SIGN, metric_validity
from .report import Report, gallery, line_plot
from .runner import Job, run_jobs, segmentation_job_metrics, write_manifest
from .selections import PooledMask
from .splits import CALIBRATION, TEST
from .stages import StagePipeline

NAME = "e6_oam_tcd"
OAM_DIR = EXTERNAL_DATA_DIR / "oam_tcd"
CALIBRATION_SHARE = 1 / 3

RGB_INDICES = (VegetationIndex.VARI, VegetationIndex.NGRDI, VegetationIndex.EXG)
PER_IMAGE = (ThresholdMethod.LI, ThresholdMethod.OTSU, ThresholdMethod.TRIANGLE, ThresholdMethod.MEAN)
POOLED = (ThresholdMethod.LI, ThresholdMethod.OTSU)
FALLBACK = "VARI/Li"                        # chosen in E1b on the Cerrado images (pre-registered)

AREAS = (500, 1_000, 2_000, 4_000, 8_000)   # px at 10 cm/px = 5 to 80 m^2 per superpixel
LAB = SlicParams(input=SlicInput.LAB, lightness_weight=0.5, target_area=1_000, compactness=10.0, sigma=0.5)


def _f(method: FusionMethod, **params) -> FusionConfig:
    return FusionConfig(method=method, params=params)


FUSIONS: dict[str, FusionConfig] = {
    "none": _f(FusionMethod.NONE),
    "persistence_h0.25": _f(FusionMethod.PERSISTENCE, persistence=0.25),
    "persistence_h1": _f(FusionMethod.PERSISTENCE, persistence=1.0),
    "persistence_h3": _f(FusionMethod.PERSISTENCE, persistence=3.0),
    "persistence_h6": _f(FusionMethod.PERSISTENCE, persistence=6.0),
    "boundary_v0.5": _f(FusionMethod.BOUNDARY, valley_sigma=3.0, valley_threshold=0.5),
    "boundary_v1": _f(FusionMethod.BOUNDARY, valley_sigma=3.0, valley_threshold=1.0),
    "rag_c3": _f(FusionMethod.RAG_THRESHOLD, color_threshold=3.0),
    "rag_c5": _f(FusionMethod.RAG_THRESHOLD, color_threshold=5.0),
}
TRANSFER = ("area_1000", "persistence_h0.25")   # config.py as calibrated on the Cerrado images

HYPOTHESES = [
    "H6.1 O fallback escolhido no E1b (VARI/Li) está entre os 3 melhores candidatos RGB em IoU com a "
    "cobertura arbórea anotada.",
    "H6.2 A fusão por persistência supera 'none' em F1 (IoU ≥ 0,5) e em melhor IoU por copa, na "
    "melhor escala, como no dossel sintético (E0).",
    "H6.3 A configuração transferida das imagens do Cerrado (1 000 px, h = 0,25) fica abaixo da "
    "melhor configuração calibrada aqui, mas acima de 'none' na mesma escala.",
    "H6.4 As métricas sem GT que falharam no E0b entre métodos de fusão também falham em imagens "
    "reais anotadas: correlação com o F1 verdadeiro dada pelo número de segmentos.",
]
DECISION_RULE = (
    "E6a: a máscara de maior IoU com a cobertura anotada (rank médio dentro de cada imagem de "
    "calibração) é a escolhida; o teste reporta IoU, precision e recall por ecorregião. E6b: com a "
    "máscara escolhida, a combinação escala × fusão de menor rank médio de F1 (IoU ≥ 0,5) nas imagens "
    "de calibração; o teste compara-a com 'none' na mesma escala e com a configuração transferida "
    "(Wilcoxon-Holm, IC bootstrap). E6c: mesma regra de validade do E0b (|ρ| ≥ 0,4 no sentido "
    "esperado, IC sem 0, e parcial dado n no sentido esperado)."
)


# ── context ───────────────────────────────────────────────────────────────────

def assign_tile_split(samples, share: float = CALIBRATION_SHARE, seed: int = 0) -> dict[str, str]:
    """Per ecoregion, the first ceil(share * n) tiles in sha1 order calibrate; the rest test."""
    groups = defaultdict(list)
    for s in samples:
        groups[s.scene_type].append(s.id)
    split = {}
    for ids in groups.values():
        ordered = sorted(ids, key=lambda i: hashlib.sha1(f"{seed}:{i}".encode()).hexdigest())
        k = max(1, int(np.ceil(share * len(ordered)))) if len(ordered) > 1 else 0
        for j, i in enumerate(ordered):
            split[i] = CALIBRATION if j < k else TEST
    if split and CALIBRATION not in split.values():       # every ecoregion has a single tile
        first = min(split, key=lambda i: hashlib.sha1(f"{seed}:{i}".encode()).hexdigest())
        split[first] = CALIBRATION
    return split


def context(n_jobs: int = 1, out_dir=None, cache_dir=None, oam_dir: Path | None = None,
            limit: int | None = None) -> Context:
    samples = tile_samples(oam_dir or OAM_DIR, limit)
    if not samples:
        raise RuntimeError(f"no downloaded OAM-TCD tile in {oam_dir or OAM_DIR}: run "
                           "`python -m tree_detection_cv.data.download_oam_tcd select ...` and `download`")
    ctx = Context(NAME, samples, assign_tile_split(samples), n_jobs, out_dir or EXPERIMENTS_DIR / NAME,
                  cache_dir or CACHE_DIR)
    ctx.oam_dir = Path(oam_dir or OAM_DIR)  # type: ignore[attr-defined]
    return ctx


def _image_id(sample) -> int:
    return int(sample.id.split("/")[-1])


def _oam_dir(job) -> str:
    return job.extra["oam_dir"]


# ── E6a: masks ────────────────────────────────────────────────────────────────

def mask_candidates(samples) -> dict[str, MaskConfig]:
    from .common import resolve_mask

    out: dict[str, MaskConfig] = {}
    for index in RGB_INDICES:
        for method in PER_IMAGE:
            out[f"{index.value}/{method.value}"] = MaskConfig(index=index, method=method)
        for method in POOLED:
            out[f"{index.value}/pooled-{method.value}"] = resolve_mask(PooledMask(index, method), samples)
    out["sem máscara"] = MaskConfig(kind="fixed", index=VegetationIndex.EXG, fixed_threshold=-1e9,
                                    min_object_size=None)
    return out


def cover_metrics(pipe: StagePipeline, job: Job, stage) -> dict:
    ref = tile_reference(_oam_dir(job), _image_id(job.sample))
    valid = ~ref.nodata_mask
    m, gt = stage.arrays["mask"] & valid, ref.cover_mask & valid
    inter = int((m & gt).sum())
    return {"iou_cover": mask_iou(m, gt), "recall": inter / max(int(gt.sum()), 1),
            "precision": inter / max(int(m.sum()), 1), "vegetation_fraction": float(m[valid].mean()),
            "cover_fraction": float(gt[valid].mean())}


# ── E6b: segmentation ─────────────────────────────────────────────────────────

def crowns_only(labels: np.ndarray, canopy: np.ndarray, share: float = 0.5) -> np.ndarray:
    """Segments lying mostly in annotated canopy groups set to 0 (ignored, see module docstring)."""
    n = int(labels.max()) + 1
    area = np.bincount(labels.ravel(), minlength=n)
    inside = np.bincount(labels.ravel(), weights=canopy.ravel().astype(float), minlength=n)
    drop = (area > 0) & (inside > share * area)
    drop[0] = False
    out = labels.copy()
    out[drop[labels]] = 0
    return out


def crown_metrics(pipe: StagePipeline, job: Job, stage) -> dict:
    ref = tile_reference(_oam_dir(job), _image_id(job.sample))
    labels = crowns_only(stage.arrays["labels"], ref.canopy_mask)
    gt = evaluate_against_masks(labels, ref.tree_labels, iou_min=0.5)
    free = segmentation_job_metrics(pipe, job, stage)
    return free | {f"gt_{k}": v for k, v in gt.items()}


def segmentation_configs(mask: MaskConfig) -> dict[str, PipelineConfig]:
    out = {}
    for a in AREAS:
        slic = LAB.model_copy(update={"target_area": a})
        for fname, f in FUSIONS.items():
            out[f"area_{a}|{fname}"] = PipelineConfig(mask=mask, slic=slic, fusion=f)
    return out


# ── run / report ──────────────────────────────────────────────────────────────

def run(ctx: Context) -> pd.DataFrame:
    oam = str(Path(ctx.oam_dir).resolve())  # type: ignore[attr-defined]
    masks = mask_candidates(ctx.samples)
    mcfgs = {n: PipelineConfig(mask=m, slic=LAB) for n, m in masks.items()}
    mjobs = [Job(s, n, c, "mask", ctx.split[s.id], {"oam_dir": oam}) for s in ctx.samples for n, c in mcfgs.items()]
    mdf = run_jobs(mjobs, ctx.cache_dir, cover_metrics, ctx.n_jobs, desc="E6a masks").drop(columns=["oam_dir"])
    ctx.save(mdf, "metrics_mask.csv")

    ranking = mean_rank(mdf, {"iou_cover": True})
    chosen_mask = ranking.index[0]
    scfgs = segmentation_configs(masks[chosen_mask])
    sjobs = [Job(s, n, c, "fusion", ctx.split[s.id], {"oam_dir": oam, "area": n.split("|")[0],
                                                      "fusion_cfg": n.split("|")[1]})
             for s in ctx.samples for n, c in scfgs.items()]
    if FALLBACK in masks and FALLBACK != chosen_mask:      # the transfer config uses the E1b fallback
        tcfg = PipelineConfig(mask=masks[FALLBACK], slic=LAB, fusion=FUSIONS[TRANSFER[1]])
        sjobs += [Job(s, "transfer", tcfg, "fusion", ctx.split[s.id],
                      {"oam_dir": oam, "area": TRANSFER[0], "fusion_cfg": "transfer"}) for s in ctx.samples]
        scfgs["transfer"] = tcfg
    sdf = run_jobs(sjobs, ctx.cache_dir, crown_metrics, ctx.n_jobs, desc="E6b segmentation")
    sdf = sdf.drop(columns=["oam_dir"])
    sdf["global_score"] = global_score(sdf)
    ctx.save(sdf, "metrics_segmentation.csv")

    refs = []
    for s in ctx.samples:
        r = tile_reference(oam, _image_id(s))
        areas = np.bincount(r.tree_labels.ravel())[1:]
        areas = areas[areas > 0]
        refs.append({"image": s.id, "scene": s.scene_type, "split": ctx.split[s.id], "n_trees": r.n_trees,
                     "median_tree_area_m2": float(np.median(areas)) * 0.01 if areas.size else np.nan,
                     "canopy_fraction": float(r.canopy_mask.mean()),
                     "cover_fraction": float(r.cover_mask.mean())})
    ctx.save(pd.DataFrame(refs), "tiles.csv")
    write_manifest(ctx.out_dir, NAME, HYPOTHESES, DECISION_RULE, {**mcfgs, **scfgs}, ctx.samples, ctx.split,
                   extra={"chosen_mask": chosen_mask, "fallback_e1b": FALLBACK, "transfer": TRANSFER,
                          "areas_px": AREAS, "gsd_m": 0.10})
    return sdf


def report(ctx: Context) -> Report:
    mdf, sdf, tiles = ctx.load("metrics_mask.csv"), ctx.load("metrics_segmentation.csv"), ctx.load("tiles.csv")
    manifest = json.loads((ctx.out_dir / "manifest.json").read_text(encoding="utf-8"))
    chosen_mask = manifest["chosen_mask"]
    rep = Report("E6 — Avaliação externa no OAM-TCD (com GT)", ctx.out_dir / "report.html",
                 f"{tiles['image'].nunique()} recortes 2048×2048 a 10 cm/px, {tiles['scene'].nunique()} "
                 f"ecorregiões; {int((tiles['split'] == CALIBRATION).sum())} de calibração")
    rep.heading("Hipóteses (registradas antes da execução)").bullets(HYPOTHESES)
    rep.heading("Regra de decisão").text(DECISION_RULE, box=True)
    rep.table(tiles.groupby(["scene", "split"]).agg(recortes=("image", "count"), copas=("n_trees", "sum"),
                                                    área_mediana_copa_m2=("median_tree_area_m2", "median"),
                                                    fração_canopy=("canopy_fraction", "median")),
              "Recortes, copas individuais anotadas, área mediana de copa e fração em grupos ('canopy', "
              "ignorada). Se a área mediana das copas for maior que a dos grupos, os ids de categoria em "
              "data/download_oam_tcd.py estão trocados.")

    # E6a
    rep.heading("E6a — Máscara RGB contra a cobertura arbórea anotada")
    ranking = mean_rank(mdf, {"iou_cover": True})
    cal = mdf[mdf["split"] == CALIBRATION].groupby("config")[["iou_cover", "recall", "precision",
                                                              "vegetation_fraction", "cover_fraction"]].median()
    ranking = ranking.join(cal)
    ctx.save(ranking.reset_index(names="config"), "ranking_mask.csv")
    pos = list(ranking.index).index(FALLBACK) + 1 if FALLBACK in ranking.index else None
    rep.text(f"Máscara escolhida na calibração: {chosen_mask}. O fallback do E1b ({FALLBACK}) ficou em "
             f"{pos}º de {len(ranking)} (H6.1: entre os 3 primeiros).", box=True)
    rep.table(ranking.head(12), "Rank médio da IoU com a cobertura anotada (calibração) e medianas")
    top = list(ranking.index[:4]) + ([FALLBACK] if FALLBACK not in ranking.index[:4] else []) + ["sem máscara"]
    rep.table(numeric_summary(mdf[mdf["config"].isin(top)], ["iou_cover", "recall", "precision"]),
              "Teste: mediana [Q1–Q3] por ecorregião")

    # E6b
    rep.heading("E6b — Delineamento de copas")
    grid = sdf[sdf["config"] != "transfer"]
    rank = mean_rank(grid, {"gt_f1": True})
    best = rank.index[0]
    best_area = best.split("|")[0]
    rep.text(f"Melhor combinação na calibração: {best} (máscara {chosen_mask}).", box=True)
    test = sdf[sdf["split"] == TEST]
    table = (test.groupby("config")[["gt_f1", "gt_precision", "gt_recall", "gt_best_iou_mean", "n_segments",
                                     "gt_over_segmentation", "gt_under_segmentation"]].median()
             .sort_values("gt_f1", ascending=False))
    ctx.save(table.reset_index(), "segmentation_test.csv")
    rep.table(table.head(15), "Teste: medianas por configuração (F1 e precisão/recall a IoU ≥ 0,5)")
    transfer = "transfer" if "transfer" in set(sdf["config"]) else f"{TRANSFER[0]}|{TRANSFER[1]}"
    rep.text(f"Configuração transferida das imagens do Cerrado: {TRANSFER[0]}, {TRANSFER[1]}, máscara "
             f"{FALLBACK} ('{transfer}').")
    refs = [c for c in (f"{best_area}|none", transfer) if c in set(sdf["config"])]
    comp = pd.concat([test_comparison(sdf, {"gt_f1": True, "gt_best_iou_mean": True}, reference=r,
                                      configs=[best, r]) for r in refs if r != best], axis=0) if refs else pd.DataFrame()
    if not comp.empty:
        rep.table(comp, f"Wilcoxon-Holm de {best} contra 'none' na mesma escala e contra a configuração "
                  "transferida (teste)")
    curve = grid.assign(area=grid["config"].str.split("|").str[0].str.replace("area_", "").astype(int),
                        fusion=grid["config"].str.split("|").str[1])
    for y, label in (("gt_f1", "F1 (IoU ≥ 0,5)"), ("gt_best_iou_mean", "melhor IoU por copa")):
        rep.figure(line_plot(curve[curve["split"] == TEST], "area", y, "fusion", band=False, logx=True,
                             title=f"{label} vs área-alvo (teste)", xlabel="área-alvo (px a 10 cm/px)",
                             ylabel=label))

    # E6c
    rep.heading("E6c — Validade das métricas sem GT em imagens reais")
    v_f1 = metric_validity(grid, target="gt_f1", require_partial=True)
    v_iou = metric_validity(grid, target="gt_best_iou_mean", require_partial=True)
    both = v_f1[["mean_rho", "ci95_low", "ci95_high", "partial_rho_given_n", "valid"]].join(
        v_iou[["mean_rho", "partial_rho_given_n", "valid"]], lsuffix="_f1", rsuffix="_iou", how="outer")
    ctx.save(both.reset_index(), "metric_validity_real.csv")
    rep.table(both, "Spearman dentro do recorte entre a métrica e o F1 / melhor IoU verdadeiros, nas "
              f"{grid['config'].nunique()} configurações; parcial dado o número de segmentos")

    _gallery(ctx, rep, sdf, [f"{best_area}|none", best, transfer])
    rep.write()
    return rep


def _gallery(ctx: Context, rep: Report, sdf: pd.DataFrame, cols: list[str]) -> None:
    from .common import crop_window, manifest_configs

    cfgs = manifest_configs(ctx)
    cols = [c for c in cols if c in cfgs]
    pipe = StagePipeline(StageCache(ctx.cache_dir))
    oam = str(Path(ctx.oam_dir).resolve())  # type: ignore[attr-defined]
    test_ids = sdf.loc[sdf["split"] == TEST, "image"].drop_duplicates().tolist()[:3]
    rows, panels = [], {}
    for s in [s for s in ctx.samples if s.id in test_ids]:
        rgb = s.rgb_unit()
        win = crop_window(rgb.shape, 600)
        ref = tile_reference(oam, _image_id(s))
        name = f"{s.id} ({s.scene_type})"
        rows.append((name, rgb[win]))
        panels[(name, "GT (copas)")] = ref.tree_labels[win]
        for c in cols:
            panels[(name, c)] = pipe.fusion(s, cfgs[c]).arrays["labels"][win]
    rep.heading("Exemplos").figure(gallery(rows, ["GT (copas)", *cols], panels,
                                           "Copas anotadas e segmentações, recorte central (teste)"))
