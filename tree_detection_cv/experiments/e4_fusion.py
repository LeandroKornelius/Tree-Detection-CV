"""
E4 — superpixel fusion on the real images.

The candidates are the configurations verified in E0 (e0_synthetic.METHODS, same names), on the
selected mask and SLIC. Families that E0 did not retain are dropped, except 'none' and the families
of SELECTED_FUSION and FUSION_ALTERNATIVE, kept as references.

Choice, fixed in advance:
    * when E0 validated reference-free measures across fusion methods, the parameter of each
      family is chosen on the CALIBRATION images by the mean rank of those measures, and the
      families are compared on the TEST images (Friedman, Wilcoxon-Holm against 'none');
    * when E0 validated none, E4 does not choose by unsupervised measures: each family keeps the
      parameter that was best on the synthetic canopies, and E4 reports on the real images what can
      be checked without ground truth (segment counts and sizes, largest segments, shape, the
      visual gallery), so that a method that collapses the canopy or does nothing is caught.
"""

from __future__ import annotations

import json

import pandas as pd

from .common import (Context, e0_note, e0_retention, e0_valid_metrics, manifest_configs, mean_rank,
                     numeric_summary, one_per_scene, resolve_mask, stage_gallery, standard_header,
                     test_comparison)
from .config import PipelineConfig
from . import e0_synthetic
from .report import Report
from .runner import Job, run_jobs, segmentation_job_metrics, write_manifest
from .selections import FUSION_ALTERNATIVE, SELECTED_FUSION, SELECTED_MASK, SELECTED_SLIC
from .splits import CALIBRATION

NAME = "e4_fusion"
DESCRIPTIVE = ["n_segments", "area_median", "area_p90", "area_max", "solidity_weighted",
               "pct_area_irregular", "boundary_contrast", "ev_lab"]

HYPOTHESES = [
    "H4.1 Os métodos retidos no E0 reduzem o número de segmentos sem criar segmentos maiores que "
    "uma copa plausível (area_max) na mata densa.",
    "H4.2 A ordem dos métodos nas imagens reais (pelas métricas validadas no E0) é a mesma do "
    "dossel sintético.",
    "H4.3 Os métodos baseados em vale (boundary, persistence) preservam mais bordas sombreadas "
    "(boundary_contrast) que os baseados só em cor.",
]
DECISION_RULE = (
    "Se o E0 validou métricas sem GT entre métodos de fusão: em cada família, o parâmetro de menor "
    "rank médio dessas métricas na CALIBRAÇÃO; as famílias são comparadas no TESTE com Friedman e "
    "Wilcoxon-Holm contra 'none', e a recomendada é a de menor rank médio no teste entre as que não "
    "são piores que 'none' em nenhuma métrica validada. Se o E0 não validou nenhuma: cada família "
    "usa o parâmetro de maior IoU no E0, a recomendada é a de maior IoU no E0 entre as retidas, e o "
    "E4 só verifica nas imagens reais que ela não colapsa nem deixa intacta a segmentação."
)


def family(name: str) -> str:
    return name.split("_")[0]


def kept_families() -> tuple[set[str], str]:
    always = {"none", SELECTED_FUSION.method.value, FUSION_ALTERNATIVE.method.value}
    ret = e0_retention()
    retained = {family(n) for n in ret.index[ret["retained"].astype(str).str.lower() == "true"]}
    return retained | always, f"retidas no E0: {', '.join(sorted(retained)) or 'nenhuma'}"


def configs(ctx: Context) -> dict[str, PipelineConfig]:
    if e0_retention() is None:
        raise RuntimeError("E4 uses the E0 results (retained methods, validated measures, best "
                           "parameters): run `python -m tree_detection_cv.experiments run e0` first")
    mask = resolve_mask(SELECTED_MASK, ctx.samples)
    fams, _ = kept_families()
    return {n: PipelineConfig(mask=mask, slic=SELECTED_SLIC, fusion=f)
            for n, f in e0_synthetic.METHODS.items() if family(n) in fams or f.method.value in fams}


def _family_of_config(df: pd.DataFrame) -> pd.Series:
    names = {n: f.method.value for n, f in e0_synthetic.METHODS.items()}
    return df["config"].map(names)


def choose(df: pd.DataFrame) -> tuple[dict[str, str], str, dict[str, bool] | None]:
    """{family: chosen config}, recommended config, and the criteria used (None = E0 fallback)."""
    df = df.assign(family=_family_of_config(df))
    valid = e0_valid_metrics("fusion") or []
    criteria = {m: e0_synthetic.EXPECTED_SIGN[m] > 0 for m in valid if m in e0_synthetic.EXPECTED_SIGN and m in df}
    chosen: dict[str, str] = {}
    if criteria:
        for fam, g in df.groupby("family"):
            chosen[fam] = mean_rank(g, criteria).index[0] if g["config"].nunique() > 1 else g["config"].iloc[0]
        return chosen, "", criteria
    ret = e0_retention()
    for fam, g in df.groupby("family"):
        names = [n for n in g["config"].unique() if n in ret.index]
        chosen[fam] = ret.loc[names, "iou"].idxmax() if names else g["config"].iloc[0]
    r = ret[ret["retained"].astype(str).str.lower() == "true"]
    recommended = r["iou"].idxmax() if not r.empty else "none"
    return chosen, recommended, None


def run(ctx: Context) -> pd.DataFrame:
    cfgs = configs(ctx)
    jobs = [Job(s, n, c, "fusion", ctx.split[s.id]) for s in ctx.samples for n, c in cfgs.items()]
    df = run_jobs(jobs, ctx.cache_dir, segmentation_job_metrics, ctx.n_jobs, desc="E4 fusion")
    df["family"] = _family_of_config(df)
    chosen, recommended, criteria = choose(df)
    ctx.save(df)
    write_manifest(ctx.out_dir, NAME, HYPOTHESES, DECISION_RULE, cfgs, ctx.samples, ctx.split,
                   extra={"families": kept_families()[1], "chosen_per_family": chosen,
                          "criteria": criteria, "recommended_e0": recommended})
    return df


def report(ctx: Context, df: pd.DataFrame | None = None) -> Report:
    df = ctx.load() if df is None else df
    manifest = json.loads((ctx.out_dir / "manifest.json").read_text(encoding="utf-8"))
    chosen, criteria = manifest["chosen_per_family"], manifest["criteria"]
    rep = Report("E4 — Fusão de superpixels", ctx.out_dir / "report.html",
                 f"{df['config'].nunique()} configurações × {df['image'].nunique()} imagens; "
                 f"famílias {manifest['families']}")
    standard_header(rep, ctx, HYPOTHESES, DECISION_RULE)
    rep.text(e0_note())

    final = df[df["config"].isin(chosen.values())]
    rep.heading("Parâmetro por família")
    rep.table(pd.DataFrame({"configuração": chosen}), "Escolhido na calibração (ou pelo E0, sem métricas validadas)")

    if criteria:
        rep.heading("Comparação no teste (métricas validadas no E0)")
        ranking = mean_rank(final, criteria, split="test")
        none_cmp = test_comparison(final, criteria, reference=chosen.get("none", "none"))
        worse = set()
        if not none_cmp.empty:
            bad = none_cmp[(none_cmp["better_than_ref"] == False) & (none_cmp["p_holm"] < 0.05)]  # noqa: E712
            worse = set(bad.index.get_level_values("config"))
            rep.table(none_cmp, "Wilcoxon-Holm contra 'none'")
        eligible = [c for c in ranking.index if c not in worse]
        rec = eligible[0] if eligible else chosen.get("none", "none")
        rep.table(ranking, "Rank médio no teste")
        rep.text(f"Recomendação: {rec}. Copie para SELECTED_FUSION em experiments/selections.py.", box=True)
    else:
        rec = manifest.get("recommended_e0") or "none"
        rep.text(f"Nenhuma métrica sem GT foi validada entre métodos de fusão no E0. Recomendação pelo "
                 f"dossel sintético: {rec}. As tabelas abaixo verificam que ela se comporta de forma "
                 "plausível nas imagens reais.", box=True)

    rep.heading("Descritivos (teste)")
    rep.table(numeric_summary(final, DESCRIPTIVE), "Mediana [Q1–Q3] por cena")
    reduction = (final.pivot_table(index="image", columns="config", values="n_segments")
                 .div(df[df["config"] == chosen.get("none", "none")].set_index("image")["n_segments"], axis=0))
    rep.table(reduction.describe().T[["mean", "min", "50%", "max"]],
              "n_segments / n_segments(none): fração de segmentos que restam (1 = nada fundido)")

    cfgs = manifest_configs(ctx)
    pick = {c: cfgs[c] for c in chosen.values() if c in cfgs}
    imgs = one_per_scene([s for s in ctx.samples if ctx.split[s.id] == CALIBRATION] or ctx.samples)
    rep.heading("Exemplos").figure(stage_gallery(imgs, pick, "fusion", ctx.cache_dir,
                                                 "Fusão por família, recorte central"))
    rep.write()
    return rep
