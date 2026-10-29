"""
E2 — SLIC input space at a fixed superpixel scale.

Candidates (experiments.selections.SELECTED_MASK, SELECTED_SLIC.target_area):
    lab_w1        CIELAB, L* weight 1 (skimage default space)
    lab_w0.5      CIELAB, L* halved: less sun/shade splitting inside a crown
    lab_w0.25     CIELAB, L* quartered
    hsv_circular  (S cos H, S sin H, w V), w = 1 and 0.5: hue without the 0/360 discontinuity
    ndvi, ndre    the multispectral index alone (registered onto the RGB)
    lab_ndvi      CIELAB + NDVI channel

Criteria, fixed in advance and measured on spaces that do NOT depend on the candidate:
    ev_lab             explained variation of CIELAB (L* weight 1): colour homogeneity of segments;
    ev_ndvi            explained variation of the NDVI: spectral homogeneity of segments;
    boundary_contrast  mean L* gradient on segment boundaries / inside segments.
Every candidate has the same target area, so the segment count is matched by design: the
dependence of EV on the number of segments, measured in E0b, does not bias this comparison
(n_segments is reported to confirm it). ev_lab favours LAB inputs and ev_ndvi favours NDVI inputs;
both are used so that neither family is judged only on its own space.
"""

from __future__ import annotations

import pandas as pd

from ..types.slic_params import SlicInput
from ..types.vegetation_index import VegetationIndex
from .common import (Context, e0_note, manifest_configs, mean_rank, numeric_summary, one_per_scene,
                     recommendation_text, resolve_mask, stage_gallery, standard_header,
                     test_comparison)
from .config import PipelineConfig
from .report import Report
from .runner import Job, run_jobs, segmentation_job_metrics, write_manifest
from .selections import SELECTED_MASK, SELECTED_SLIC
from .splits import CALIBRATION

NAME = "e2_slic_input"
CRITERIA = {"ev_lab": True, "ev_ndvi": True, "boundary_contrast": True}

HYPOTHESES = [
    "H2.1 Reduzir o peso de L* (0,5 ou 0,25) diminui a divisão sol/sombra dentro da copa sem perder "
    "aderência às bordas (boundary_contrast não cai).",
    "H2.2 O HSV circular não supera o LAB: H é instável em pixels pouco saturados (sombra).",
    "H2.3 NDVI/NDRE sozinhos dão segmentos espectralmente homogêneos (ev_ndvi alto) mas bordas mal "
    "localizadas no RGB (boundary_contrast baixo), pela resolução e pelo registro do multiespectral.",
]
DECISION_RULE = (
    "Na(s) imagem(ns) de CALIBRAÇÃO, rank médio dentro de cada imagem de ev_lab, ev_ndvi e "
    "boundary_contrast (maior = melhor); o menor rank médio é a entrada selecionada. Nas imagens de "
    "TESTE, Friedman e Wilcoxon-Holm de cada entrada contra a selecionada."
)


def configs(ctx: Context) -> dict[str, PipelineConfig]:
    mask = resolve_mask(SELECTED_MASK, ctx.samples)
    base = SELECTED_SLIC
    variants = {
        "lab_w1": base.model_copy(update={"input": SlicInput.LAB, "lightness_weight": 1.0}),
        "lab_w0.5": base.model_copy(update={"input": SlicInput.LAB, "lightness_weight": 0.5}),
        "lab_w0.25": base.model_copy(update={"input": SlicInput.LAB, "lightness_weight": 0.25}),
        "hsv_circular": base.model_copy(update={"input": SlicInput.HSV_CIRCULAR, "lightness_weight": 1.0}),
        "hsv_circular_w0.5": base.model_copy(update={"input": SlicInput.HSV_CIRCULAR, "lightness_weight": 0.5}),
        "ndvi": base.model_copy(update={"input": SlicInput.NDVI}),
        "ndre": base.model_copy(update={"input": SlicInput.NDRE}),
        "lab_ndvi": base.model_copy(update={"input": SlicInput.LAB_NDVI, "lightness_weight": 1.0}),
    }
    if any(s.load_raster(VegetationIndex.NDRE) is None for s in ctx.samples):
        variants.pop("ndre")
    return {k: PipelineConfig(mask=mask, slic=v) for k, v in variants.items()}


def run(ctx: Context) -> pd.DataFrame:
    cfgs = configs(ctx)
    jobs = [Job(s, n, c, "superpixels", ctx.split[s.id]) for s in ctx.samples for n, c in cfgs.items()]
    df = run_jobs(jobs, ctx.cache_dir, segmentation_job_metrics, ctx.n_jobs, desc="E2 SLIC input")
    ctx.save(df)
    write_manifest(ctx.out_dir, NAME, HYPOTHESES, DECISION_RULE, cfgs, ctx.samples, ctx.split,
                   extra={"criteria": CRITERIA})
    return df


def report(ctx: Context, df: pd.DataFrame | None = None) -> Report:
    df = ctx.load() if df is None else df
    rep = Report("E2 — Espaço de entrada do SLIC", ctx.out_dir / "report.html",
                 f"{df['config'].nunique()} entradas × {df['image'].nunique()} imagens, mesma área-alvo")
    standard_header(rep, ctx, HYPOTHESES, DECISION_RULE)
    rep.text(e0_note())

    ranking = mean_rank(df, CRITERIA)
    ctx.save(ranking.reset_index(names="config"), "ranking_calibration.csv")
    rep.heading("Seleção (imagens de calibração)")
    rep.text(recommendation_text(ranking, DECISION_RULE), box=True).table(ranking, "Rank médio")
    control = df.groupby("config")[["n_segments", "area_median"]].median()
    if "filled_pixels" in df:
        control["filled_pixels (máx.)"] = df.groupby("config")["filled_pixels"].max()
        control["imagens com remendo"] = df.assign(f=df["filled_pixels"] > 0).groupby("config")["f"].sum()
    rep.table(control,
              "Número de segmentos e área mediana (controle: devem ser semelhantes entre entradas)")

    rep.heading("Teste")
    rep.table(numeric_summary(df, [*CRITERIA, "solidity_weighted"]), "Mediana [Q1–Q3] por cena")
    comp = test_comparison(df, CRITERIA, reference=ranking.index[0])
    if not comp.empty:
        rep.table(comp, f"Friedman e Wilcoxon-Holm contra {ranking.index[0]}")

    cfgs = manifest_configs(ctx)
    imgs = one_per_scene([s for s in ctx.samples if ctx.split[s.id] == CALIBRATION] or ctx.samples)
    rep.heading("Exemplos").figure(stage_gallery(imgs, cfgs, "superpixels", ctx.cache_dir,
                                                 "Superpixels por entrada, recorte central"))
    rep.write()
    return rep
