"""
E1b — RGB fallback for the vegetation mask: which RGB index and threshold best reproduce the
NDVI mask, for imagery without a multispectral band (e.g. OAM-TCD, NEON RGB).

There is no ground truth: the reference is the mask the pipeline uses when the NDVI exists
(selections.SELECTED_MASK). Every number here is AGREEMENT with that mask, not accuracy: a
fallback that copies an NDVI error scores well. It answers "how much is lost by switching index".

Per image and candidate:
    iou_vs_ndvi   |RGB ∩ NDVI| / |RGB ∪ NDVI|
    recall        |RGB ∩ NDVI| / |NDVI|   share of the NDVI vegetation the RGB mask keeps
    precision     |RGB ∩ NDVI| / |RGB|    share of the RGB vegetation the NDVI also calls vegetation
    fraction_ratio  vegetated fraction RGB / NDVI
"""

from __future__ import annotations

import pandas as pd

from .common import (Context, manifest_configs, mean_rank, numeric_summary, one_per_scene,
                     resolve_mask, stage_gallery, standard_header, test_comparison)
from .config import PipelineConfig
from .e1_mask import candidates
from .report import Report
from .runner import Job, run_jobs, write_manifest
from .selections import SELECTED_MASK, SELECTED_SLIC
from .splits import CALIBRATION, TEST
from .stages import StagePipeline

NAME = "e1b_rgb_fallback"
CRITERIA = {"iou_vs_ndvi": True}
REPORTED = ["iou_vs_ndvi", "recall", "precision", "fraction_ratio", "vegetation_fraction"]

HYPOTHESES = [
    "H1b.1 As máscaras RGB perdem sobretudo copa sombreada: na mata, recall (parte da vegetação NDVI "
    "mantida) menor que precision (parte da vegetação RGB confirmada pelo NDVI).",
    "H1b.2 A concordância com o NDVI é maior nas árvores de rua (contraste forte com solo e asfalto) "
    "do que na mata densa e na aberta.",
    "H1b.3 Limiares que forçam duas classes por imagem (Otsu, Isodata, Mean) concordam menos com o "
    "NDVI na mata densa do que Li e o limiar do conjunto.",
]
DECISION_RULE = (
    "Referência: a máscara de SELECTED_MASK (NDVI). Na(s) imagem(ns) de CALIBRAÇÃO, cada candidato RGB "
    "recebe o rank, dentro de cada imagem, da IoU com a referência; o menor rank médio é o fallback. "
    "Nas imagens de TESTE reportam-se IoU, recall, precision e razão de frações por cena dos 5 "
    "primeiros, com Friedman e Wilcoxon-Holm contra o escolhido. Os números medem concordância com o "
    "NDVI, não acurácia."
)


def rgb_candidates(samples) -> dict:
    return {n: m for n, m in candidates(samples).items() if m.index.is_rgb_only}


def agreement_metrics(pipe: StagePipeline, job: Job, stage) -> dict:
    ref = pipe.mask(job.sample, job.extra["reference"]).arrays["mask"]
    m = stage.arrays["mask"]
    inter, union = int((m & ref).sum()), int((m | ref).sum())
    n_ref, n_m = int(ref.sum()), int(m.sum())
    return {"iou_vs_ndvi": inter / union if union else 1.0,
            "recall": inter / n_ref if n_ref else float("nan"),
            "precision": inter / n_m if n_m else float("nan"),
            "fraction_ratio": n_m / n_ref if n_ref else float("nan"),
            "vegetation_fraction": float(m.mean()), "reference_fraction": float(ref.mean())}


def run(ctx: Context) -> pd.DataFrame:
    reference = resolve_mask(SELECTED_MASK, ctx.samples)
    masks = rgb_candidates(ctx.samples)
    cfgs = {n: PipelineConfig(mask=m, slic=SELECTED_SLIC) for n, m in masks.items()}
    jobs = [Job(s, n, c, "mask", ctx.split[s.id], {"reference": reference})
            for s in ctx.samples for n, c in cfgs.items()]
    df = run_jobs(jobs, ctx.cache_dir, agreement_metrics, ctx.n_jobs, desc="E1b RGB fallback")
    df = df.drop(columns=["reference"], errors="ignore")
    df["index"] = df["config"].str.split("/").str[0]
    ctx.save(df)
    write_manifest(ctx.out_dir, NAME, HYPOTHESES, DECISION_RULE,
                   {**cfgs, "_reference": PipelineConfig(mask=reference, slic=SELECTED_SLIC)},
                   ctx.samples, ctx.split, extra={"reference": reference.model_dump(mode="json")})
    return df


def report(ctx: Context, df: pd.DataFrame | None = None) -> Report:
    df = ctx.load() if df is None else df
    rep = Report("E1b — Fallback RGB da máscara", ctx.out_dir / "report.html",
                 f"{df['config'].nunique()} candidatos RGB × {df['image'].nunique()} imagens; "
                 "referência = máscara NDVI selecionada no E1")
    standard_header(rep, ctx, HYPOTHESES, DECISION_RULE)

    ranking = mean_rank(df, CRITERIA)
    cal = df[df["split"] == CALIBRATION].groupby("config")[REPORTED].median()
    ranking = ranking.join(cal)
    ctx.save(ranking.reset_index(names="config"), "ranking_calibration.csv")
    best = ranking.index[0]
    rep.heading("Seleção (imagens de calibração)")
    rep.text(f"Fallback RGB recomendado: {best} (IoU mediana com o NDVI na calibração "
             f"{ranking.loc[best, 'iou_vs_ndvi']:.2f}). Números = concordância com o NDVI, não acurácia.",
             box=True)
    rep.table(ranking.head(15), "15 primeiros pelo rank médio da IoU com o NDVI, com as medianas na calibração")

    top = list(ranking.index[:5])
    test = df[df["split"] == TEST]
    rep.heading("Teste")
    rep.table(numeric_summary(test[test["config"].isin(top)], REPORTED), "Mediana [Q1–Q3] por cena, 5 primeiros")
    comp = test_comparison(df, CRITERIA, reference=best, configs=top)
    if not comp.empty:
        rep.table(comp, f"Friedman e Wilcoxon-Holm contra {best} (imagens de teste)")
    med = test.groupby(["index", "config", "scene"])["iou_vs_ndvi"].median()
    per_index = med.groupby(["index", "scene"]).max().unstack()
    rep.table(per_index, "Melhor IoU mediana alcançável por índice e cena (teto de cada índice)")

    cfgs = manifest_configs(ctx)
    gal = {"NDVI (referência)": cfgs["_reference"], **{c: cfgs[c] for c in top[:3]}}
    imgs = one_per_scene([s for s in ctx.samples if ctx.split[s.id] == CALIBRATION] or ctx.samples)
    rep.heading("Exemplos").figure(stage_gallery(imgs, gal, "mask", ctx.cache_dir,
                                                 "Máscara NDVI e os 3 melhores fallbacks RGB (escurecido = não vegetação)"))
    rep.write()
    return rep
