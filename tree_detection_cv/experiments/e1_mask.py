"""
E1 — vegetation mask: which index and which threshold.

Candidates
    per-image global thresholds  {Otsu, Li, Yen, Triangle, Isodata, Mean} x {NDVI, NDRE, NGRDI, VARI, ExG}
    per-image local threshold    skimage threshold_local (config.THRESHOLD_LOCAL) on NDVI and ExG
    dataset-level thresholds     pooled {Otsu, Li} over all images, per index (PooledMask)
    physical cut                 crown_mask, NDVI T = 0 (reference of the legacy pipeline)

There is no ground truth, so the choice uses three reference-free criteria, fixed in advance:
    consensus_iou     IoU with the pixel-wise majority of all candidates of the image: agreement
                      with what most reasonable alternatives call vegetation (it rewards the
                      'typical' answer, not the correct one; stated as such);
    components_per_mpx, holes_per_mpx   fragmentation: dense canopy cut into pieces or perforated
                      by a forced two-class split is the failure seen in the legacy notebooks.
The separability of each index (Otsu's eta = between-class / total variance) is reported to
explain the index choice; it does not depend on the threshold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.filters import threshold_otsu

from ..evaluation.unsupervised import mask_iou
from ..types.mask_config import MaskConfig
from ..types.threshold_methods import ThresholdMethod
from ..types.vegetation_index import VegetationIndex
from .cache import StageCache
from .common import (Context, manifest_configs, mean_rank, numeric_summary, one_per_scene, recommendation_text,
                     resolve_mask, stage_gallery, standard_header, test_comparison)
from .config import PipelineConfig
from .report import Report
from .runner import Job, mask_job_metrics, run_jobs, write_manifest
from .selections import SELECTED_SLIC, PooledMask
from .splits import CALIBRATION
from .stages import StagePipeline

NAME = "e1_mask"
INDICES = (VegetationIndex.NDVI, VegetationIndex.NDRE, VegetationIndex.NGRDI, VegetationIndex.VARI,
           VegetationIndex.EXG)
GLOBAL = (ThresholdMethod.OTSU, ThresholdMethod.LI, ThresholdMethod.YEN, ThresholdMethod.TRIANGLE,
          ThresholdMethod.ISODATA, ThresholdMethod.MEAN)
LOCAL_INDICES = (VegetationIndex.NDVI, VegetationIndex.EXG)
POOLED = (ThresholdMethod.OTSU, ThresholdMethod.LI)

CRITERIA = {"consensus_iou": True, "components_per_mpx": False, "holes_per_mpx": False}

HYPOTHESES = [
    "H1.1 Limiares por imagem que forçam duas classes (Otsu, Isodata, Mean) fragmentam a mata densa "
    "(mais componentes e buracos por Mpx) do que limiares do conjunto (pooled) e o corte físico.",
    "H1.2 O corte físico NDVI T=0 inclui solo exposto (NDVI 0,1–0,2): fração vegetada maior que a "
    "de qualquer limiar estimado, nas cenas com solo.",
    "H1.3 Os índices multiespectrais (NDVI, NDRE) separam vegetação e solo melhor que os RGB "
    "(η de Otsu maior).",
]
DECISION_RULE = (
    "Na(s) imagem(ns) de CALIBRAÇÃO, cada candidato recebe o rank médio, dentro de cada imagem, de "
    "consensus_iou (maior = melhor), components_per_mpx e holes_per_mpx (menor = melhor); o menor "
    "rank médio é a máscara selecionada. Empates: maior η do índice. Nas imagens de TESTE reportam-se "
    "os mesmos critérios dos 5 primeiros colocados, com Friedman e Wilcoxon-Holm contra o selecionado."
)

# Amendment written AFTER the first run on the real images (2026-10-20), kept apart from the
# pre-registered rule above so that both are reported. Reason: components_per_mpx and
# holes_per_mpx are minimised by degenerate masks (empty or almost full): the Yen masks of the RGB
# indices came out empty (vegetated fraction 0.000) and ranked best in fragmentation, and the
# pre-registered winner (VARI/pooled-Li) marked 99% of the dense and open forest images.
MIN_VEGETATION_FRACTION = 0.01
AMENDMENT = (
    "Emenda (escrita depois da primeira execução nas imagens reais): fragmentação só é comparável "
    "entre máscaras plausíveis, porque máscaras vazias ou quase cheias não têm componentes nem "
    "buracos. Concorre apenas o candidato que, em TODAS as imagens de calibração, (i) tem fração "
    f"vegetada ≥ {MIN_VEGETATION_FRACTION:g} e (ii) está na metade superior de consensus_iou da "
    "imagem (limite relativo, sem valor absoluto escolhido pelos resultados). Entre esses, vale o "
    "rank médio pré-registrado dos três critérios. O resultado da regra original é mantido no "
    "relatório."
)


def eligible_configs(df: pd.DataFrame) -> list[str]:
    """Candidates that pass the plausibility gate of the amendment in every calibration image."""
    cal = df[df["split"] == CALIBRATION]
    rank = cal.groupby("image")["consensus_iou"].rank(ascending=False, method="average")
    k = cal.groupby("image")["config"].transform("nunique")
    ok = (rank <= k / 2) & (cal["vegetation_fraction"] >= MIN_VEGETATION_FRACTION)
    passed = ok.groupby(cal["config"]).all()
    return list(passed.index[passed])


def _ranked(df: pd.DataFrame, eta: pd.Series) -> pd.DataFrame:
    ranking = mean_rank(df, CRITERIA)
    ranking["index_eta"] = [eta.get(c.split("/")[0], np.nan) for c in ranking.index]
    return ranking.sort_values(["mean_rank", "index_eta"], ascending=[True, False])


def candidates(samples) -> dict[str, MaskConfig]:
    indices = available_indices(samples)
    out: dict[str, MaskConfig] = {}
    for index in indices:
        for method in GLOBAL:
            out[f"{index.value}/{method.value}"] = MaskConfig(index=index, method=method)
    for index in (i for i in LOCAL_INDICES if i in indices):
        out[f"{index.value}/Local"] = MaskConfig(index=index, method=ThresholdMethod.LOCAL)
    for index in indices:
        for method in POOLED:
            out[f"{index.value}/pooled-{method.value}"] = resolve_mask(PooledMask(index, method), samples)
    if VegetationIndex.NDVI in indices:
        out["NDVI/T=0 (crown)"] = MaskConfig(kind="crown", index=VegetationIndex.NDVI)
    return out


def available_indices(samples) -> list[VegetationIndex]:
    """Indices that exist for every image (an NDRE missing in one image drops NDRE)."""
    return [i for i in INDICES if i.is_rgb_only or all(s.load_raster(i) is not None for s in samples)]


# ── per-image consensus (second pass over the cached masks) ───────────────────

def consensus_rows(sample, masks: dict[str, MaskConfig], cache_root) -> list[dict]:
    pipe = StagePipeline(StageCache(cache_root))
    votes = None
    for cfg in masks.values():
        m = pipe.mask(sample, cfg).arrays["mask"]
        votes = m.astype(np.uint8) if votes is None else votes + m
    majority = votes * 2 > len(masks)
    rows = []
    for name, cfg in masks.items():
        m = pipe.mask(sample, cfg).arrays["mask"]
        rows.append({"image": sample.id, "config": name, "consensus_iou": mask_iou(m, majority)})
    return rows


def separability_rows(sample) -> list[dict]:
    """Otsu's eta of every index of the image (fraction of the variance explained by two classes)."""
    rows = []
    for index in INDICES:
        try:
            v = sample.vegetation_index(index)
        except FileNotFoundError:
            continue
        v = np.squeeze(v).astype(np.float64)
        v = v[np.isfinite(v)]
        if v.size > 2_000_000:
            v = np.random.default_rng(0).choice(v, 2_000_000, replace=False)
        t = threshold_otsu(v)
        lo, hi = v[v < t], v[v >= t]
        w0, w1 = lo.size / v.size, hi.size / v.size
        between = w0 * w1 * (hi.mean() - lo.mean()) ** 2 if lo.size and hi.size else 0.0
        rows.append({"image": sample.id, "scene": sample.scene_type, "index": index.value,
                     "otsu_eta": float(between / v.var()) if v.var() > 0 else np.nan})
    return rows


# ── run / report ──────────────────────────────────────────────────────────────

def run(ctx: Context) -> pd.DataFrame:
    from joblib import Parallel, delayed

    masks = candidates(ctx.samples)
    configs = {n: PipelineConfig(mask=m, slic=SELECTED_SLIC) for n, m in masks.items()}
    jobs = [Job(s, n, c, "mask", ctx.split[s.id]) for s in ctx.samples for n, c in configs.items()]
    df = run_jobs(jobs, ctx.cache_dir, mask_job_metrics, ctx.n_jobs, desc="E1 masks")
    df["index"] = df["config"].str.split("/").str[0]

    root = str(ctx.cache_dir)
    cons = Parallel(n_jobs=ctx.n_jobs)(delayed(consensus_rows)(s, masks, root) for s in ctx.samples)
    df = df.merge(pd.DataFrame([r for rows in cons for r in rows]), on=["image", "config"])
    sep = Parallel(n_jobs=ctx.n_jobs)(delayed(separability_rows)(s) for s in ctx.samples)

    ctx.save(df)
    ctx.save(pd.DataFrame([r for rows in sep for r in rows]), "separability.csv")
    write_manifest(ctx.out_dir, NAME, HYPOTHESES, DECISION_RULE, configs, ctx.samples, ctx.split,
                   extra={"criteria": CRITERIA,
                          "pooled_thresholds": {n: m.fixed_threshold for n, m in masks.items() if m.kind == "fixed"}})
    return df


def report(ctx: Context, df: pd.DataFrame | None = None) -> Report:
    df = ctx.load() if df is None else df
    sep = ctx.load("separability.csv")
    rep = Report("E1 — Máscara de vegetação", ctx.out_dir / "report.html",
                 f"{df['config'].nunique()} candidatos × {df['image'].nunique()} imagens")
    standard_header(rep, ctx, HYPOTHESES, DECISION_RULE)

    eta = sep.groupby("index")["otsu_eta"].median()
    original = _ranked(df, eta)
    ctx.save(original.reset_index(names="config"), "ranking_calibration_original.csv")
    eligible = eligible_configs(df)
    ranking = _ranked(df[df["config"].isin(eligible)], eta) if eligible else original
    ctx.save(ranking.reset_index(names="config"), "ranking_calibration.csv")
    fractions = (df[df["split"] == CALIBRATION]
                 .pivot_table(index="config", columns="scene", values="vegetation_fraction"))

    rep.heading("Seleção (imagens de calibração)")
    rep.text(AMENDMENT, box=True)
    rep.text(recommendation_text(ranking, DECISION_RULE + " " + AMENDMENT), box=True)
    rep.table(ranking.head(15).join(fractions), f"{len(eligible)} candidatos plausíveis, pelo rank médio "
              "na calibração, com a fração vegetada de cada cena")
    rep.heading("Regra original (pré-registrada), para registro")
    rep.text(f"Pela regra original a recomendação seria {original.index[0]} "
             f"(rank médio {original['mean_rank'].iloc[0]:.2f}).")
    rep.table(original.head(15).join(fractions), "15 primeiros pela regra original, com a fração vegetada")
    try:
        import json

        path = ctx.out_dir / "manifest.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest["amendment"] = {"text": AMENDMENT, "eligible": eligible,
                                 "original_winner": original.index[0], "amended_winner": ranking.index[0]}
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    except FileNotFoundError:
        pass

    top = list(ranking.index[:5])
    rep.heading("Teste")
    rep.table(numeric_summary(df[df["config"].isin(top)], [*CRITERIA, "vegetation_fraction"]),
              "Mediana [Q1–Q3] por cena, 5 primeiros colocados")
    comp = test_comparison(df, CRITERIA, reference=top[0], configs=top)
    if not comp.empty:
        rep.table(comp, f"Friedman e Wilcoxon-Holm contra {top[0]} (imagens de teste)")

    rep.heading("Hipóteses H1.1–H1.3")
    forced = df["config"].str.contains("/(?:Otsu|Isodata|Mean)$")
    pooled = df["config"].str.contains("pooled")
    fam = np.select([forced, pooled, df["config"].str.contains("crown")],
                    ["por imagem (Otsu/Isodata/Mean)", "conjunto (pooled)", "corte físico T=0"], "outros")
    rep.table(numeric_summary(df.assign(config=fam), ["components_per_mpx", "holes_per_mpx",
                                                     "vegetation_fraction"], split=None),
              "H1.1/H1.2 — fragmentação e fração vegetada por família de limiar (todas as imagens)")
    rep.table(sep.pivot_table(index="scene", columns="index", values="otsu_eta", aggfunc="median"),
              "H1.3 — η de Otsu mediano por cena e índice (maior = classes mais separáveis)")

    configs = manifest_configs(ctx)
    gal = {n: configs[n] for n in [*top[:4], "NDVI/T=0 (crown)"] if n in configs}
    sample_imgs = one_per_scene([s for s in ctx.samples if ctx.split[s.id] == CALIBRATION] or ctx.samples)
    rep.heading("Exemplos").figure(stage_gallery(sample_imgs, gal, "mask", ctx.cache_dir,
                                                 "Máscaras (escurecido = não vegetação), recorte central"))
    rep.write()
    return rep
