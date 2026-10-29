"""
E3 — superpixel scale (target area) and compactness.

E3a  target area swept geometrically at the selected input (SELECTED_SLIC), compactness fixed.
     Scale-selection measures from the OBIA literature, all reference-free:
        Global Score (Johnson & Xie, 2011): weighted variance + Moran's I, min-max normalised
            across the scales of each image; its minimum balances under- and over-segmentation.
        ESP (Dragut et al., 2010): local variance LV (mean within-segment std) vs scale and its
            rate of change ROC-LV = 100 (LV_l - LV_{l-1}) / LV_{l-1}; peaks of ROC-LV mark scales
            at which segments match image objects.
E3b  compactness swept at the area chosen in E3a.

Which E3a measure decides is set by E0b (scale context): Global Score if E0 validated it;
otherwise any measure E0 validated across scales; otherwise the first ROC-LV peak (ESP), which
E0 cannot validate (it needs a fine scale grid) and is therefore reported as unvalidated.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..evaluation.unsupervised import global_score
from .common import (Context, e0_note, e0_valid_metrics, manifest_configs, mean_rank,
                     numeric_summary, one_per_scene, resolve_mask, stage_gallery, standard_header,
                     test_comparison)
from .config import PipelineConfig
from .report import Report, line_plot
from .runner import Job, run_jobs, segmentation_job_metrics, write_manifest
from .selections import SELECTED_MASK, SELECTED_SLIC
from .splits import CALIBRATION

NAME = "e3_scale"
AREAS = (500, 750, 1000, 1500, 2000, 3000, 4000, 6000, 8000, 12000)
COMPACTNESS = (2.5, 5.0, 10.0, 20.0, 40.0)
COMPACTNESS_CRITERIA = {"boundary_contrast": True, "solidity_weighted": True}
EXPECTED = {"global_score": False, "weighted_variance": False, "morans_i": False, "ev_lab": True,
            "local_variance": False, "boundary_contrast": True, "solidity_weighted": True,
            "pct_area_irregular": False}            # higher is better?

HYPOTHESES = [
    "H3.1 O Global Score tem mínimo interior na faixa de áreas testada (nem a menor nem a maior "
    "área), em todas as cenas.",
    "H3.2 A área de menor Global Score difere entre cenas (copas de tamanhos diferentes). Como a "
    "área-alvo já normaliza pela área vegetada, a diferença reflete o tamanho das copas e não a "
    "densidade; se existir, uma área única é um compromisso e a perda por cena é reportada.",
    "H3.3 A compacidade troca aderência à borda (boundary_contrast) por regularidade (solidez): as "
    "duas medidas variam em sentidos opostos com a compacidade.",
]
DECISION_RULE = (
    "E3a: se o E0 validou o Global Score entre escalas, a área selecionada é a de menor rank médio "
    "de Global Score nas imagens de CALIBRAÇÃO; senão, a de menor rank médio das métricas que o E0 "
    "validou entre escalas; se nenhuma, o primeiro pico da curva mediana de ROC-LV (ESP). "
    "E3b: na área escolhida, a compacidade de menor rank médio de boundary_contrast e "
    "solidity_weighted (maior = melhor). Teste: Friedman e Wilcoxon-Holm contra a escolha."
)


def _mask(ctx: Context):
    return resolve_mask(SELECTED_MASK, ctx.samples)


def area_configs(ctx: Context, mask=None) -> dict[str, PipelineConfig]:
    mask = mask or _mask(ctx)
    return {f"area_{a}": PipelineConfig(mask=mask, slic=SELECTED_SLIC.model_copy(update={"target_area": a}))
            for a in AREAS}


def compactness_configs(mask, area: int) -> dict[str, PipelineConfig]:
    return {f"c_{c:g}": PipelineConfig(mask=mask, slic=SELECTED_SLIC.model_copy(
        update={"target_area": area, "compactness": c})) for c in COMPACTNESS}


# ── ESP ───────────────────────────────────────────────────────────────────────

def esp_curve(df: pd.DataFrame) -> pd.DataFrame:
    """LV and ROC-LV per image, ordered by target area."""
    out = []
    for image, g in df.sort_values("target_area").groupby("image"):
        lv = g["local_variance"].to_numpy()
        roc = np.r_[np.nan, 100 * np.diff(lv) / lv[:-1]]
        out.append(g[["image", "scene", "split", "target_area"]].assign(lv=lv, roc_lv=roc))
    return pd.concat(out, ignore_index=True)


def first_peak(x: np.ndarray, y: np.ndarray) -> float | None:
    """x at the first interior local maximum of y (NaNs ignored)."""
    ok = np.isfinite(y)
    x, y = x[ok], y[ok]
    for i in range(1, len(y) - 1):
        if y[i] > y[i - 1] and y[i] >= y[i + 1]:
            return float(x[i])
    return None


def choose_area(df: pd.DataFrame) -> tuple[int, str]:
    """(area, reason) by the pre-registered rule, on the calibration images."""
    cal = df[df["split"] == CALIBRATION]
    valid = e0_valid_metrics("scale") or []
    if "global_score" in valid:
        criteria, why = {"global_score": False}, "Global Score (validado no E0 entre escalas)"
    elif valid:
        criteria = {m: EXPECTED[m] for m in valid if m in EXPECTED}
        why = f"métricas validadas no E0 entre escalas: {', '.join(criteria)}"
    else:
        criteria = {}
    if criteria:
        ranking = mean_rank(df, criteria)
        return int(ranking.index[0].split("_")[1]), f"menor rank médio de {why}"
    curve = esp_curve(cal).groupby("target_area")["roc_lv"].median()
    peak = first_peak(curve.index.to_numpy(float), curve.to_numpy())
    if peak is not None:
        return int(peak), "primeiro pico da ROC-LV mediana (ESP; não validado no E0)"
    return int(SELECTED_SLIC.target_area), "sem pico de ROC-LV: mantida a área de selections.py"


# ── run / report ──────────────────────────────────────────────────────────────

def run(ctx: Context) -> pd.DataFrame:
    mask = _mask(ctx)
    cfgs = area_configs(ctx, mask)
    jobs = [Job(s, n, c, "superpixels", ctx.split[s.id], {"target_area": c.slic.target_area})
            for s in ctx.samples for n, c in cfgs.items()]
    df = run_jobs(jobs, ctx.cache_dir, segmentation_job_metrics, ctx.n_jobs, desc="E3a area")
    df["global_score"] = global_score(df)
    area, why = choose_area(df)

    ccfgs = compactness_configs(mask, area)
    cjobs = [Job(s, n, c, "superpixels", ctx.split[s.id], {"compactness": c.slic.compactness})
             for s in ctx.samples for n, c in ccfgs.items()]
    cdf = run_jobs(cjobs, ctx.cache_dir, segmentation_job_metrics, ctx.n_jobs, desc="E3b compactness")

    ctx.save(df, "metrics_area.csv")
    ctx.save(cdf, "metrics_compactness.csv")
    ctx.save(esp_curve(df), "esp.csv")
    write_manifest(ctx.out_dir, NAME, HYPOTHESES, DECISION_RULE, {**cfgs, **ccfgs}, ctx.samples,
                   ctx.split, extra={"chosen_area": area, "chosen_area_reason": why,
                                     "areas": AREAS, "compactness": COMPACTNESS})
    return df


def report(ctx: Context) -> Report:
    import json

    df, cdf, esp = ctx.load("metrics_area.csv"), ctx.load("metrics_compactness.csv"), ctx.load("esp.csv")
    manifest = json.loads((ctx.out_dir / "manifest.json").read_text(encoding="utf-8"))
    area, why = manifest["chosen_area"], manifest["chosen_area_reason"]
    rep = Report("E3 — Escala e compacidade do SLIC", ctx.out_dir / "report.html",
                 f"{len(AREAS)} áreas-alvo e {len(COMPACTNESS)} compacidades × {df['image'].nunique()} imagens")
    standard_header(rep, ctx, HYPOTHESES, DECISION_RULE)
    rep.text(e0_note())

    rep.heading("E3a — Área-alvo")
    rep.text(f"Área selecionada: {area} px — {why}.", box=True)
    for y, label in (("global_score", "Global Score (menor = melhor)"), ("local_variance", "LV (ESP)"),
                     ("boundary_contrast", "contraste de borda"), ("n_segments", "número de segmentos")):
        rep.figure(line_plot(df, "target_area", y, "scene", logx=True, title=label,
                             xlabel="área-alvo (px)", ylabel=label))
    rep.figure(line_plot(esp, "target_area", "roc_lv", "scene", logx=True, title="ROC-LV (ESP)",
                         xlabel="área-alvo (px)", ylabel="ROC-LV (%)"))
    gs_min = df.loc[df.groupby("image")["global_score"].idxmin(), ["image", "scene", "split", "target_area"]]
    rep.table(gs_min.set_index("image"), "Área de menor Global Score por imagem (H3.1: interior = "
              f"nem {AREAS[0]} nem {AREAS[-1]})")

    rep.heading("E3b — Compacidade")
    ranking = mean_rank(cdf, COMPACTNESS_CRITERIA)
    ctx.save(ranking.reset_index(names="config"), "ranking_compactness.csv")
    best = ranking.index[0]
    rep.text(f"Compacidade selecionada: {best.split('_')[1]} (área {area} px). Copie para "
             "SELECTED_SLIC em experiments/selections.py.", box=True)
    rep.table(ranking, "Rank médio na calibração")
    rep.table(numeric_summary(cdf, [*COMPACTNESS_CRITERIA, "ev_lab", "n_segments"]), "Teste: mediana [Q1–Q3]")
    comp = test_comparison(cdf, COMPACTNESS_CRITERIA, reference=best)
    if not comp.empty:
        rep.table(comp, f"Friedman e Wilcoxon-Holm contra {best}")
    rep.figure(line_plot(cdf, "compactness", "boundary_contrast", "scene", logx=True,
                         title="H3.3 — contraste de borda vs compacidade", xlabel="compacidade"))
    rep.figure(line_plot(cdf, "compactness", "solidity_weighted", "scene", logx=True,
                         title="H3.3 — solidez ponderada vs compacidade", xlabel="compacidade"))

    cfgs = manifest_configs(ctx)
    pick = {k: cfgs[k] for k in (f"area_{AREAS[1]}", f"area_{area}", f"area_{AREAS[-2]}") if k in cfgs}
    imgs = one_per_scene([s for s in ctx.samples if ctx.split[s.id] == CALIBRATION] or ctx.samples)
    rep.heading("Exemplos").figure(stage_gallery(imgs, pick, "superpixels", ctx.cache_dir,
                                                 "Superpixels em três escalas, recorte central"))
    rep.write()
    return rep
