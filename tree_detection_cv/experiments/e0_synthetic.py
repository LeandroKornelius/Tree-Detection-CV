"""
E0 — verification on synthetic canopies with known crowns.

Two questions, answered where the truth is known, before any real image is used:
    E0a  Does each fusion method do what it claims? Best IoU per crown vs the depth of the shadow
         valley between crowns, with and without brightness steps and colour differences between
         neighbouring crowns.
    E0b  Do the reference-free measures rank segmentations the way the true IoU does? Within each
         scene, Spearman correlation between every measure and the best IoU, across the fusion
         methods (E0a) and across SLIC scales (E0b). A measure is used in E2-E4 only if it passes
         in both contexts; the partial correlation controlling for the number of segments shows
         whether a measure carries information beyond the segment count.

Factors (CanopySpec): valley_depth (L* drop at crown borders), brightness_sd (L* steps between
crowns), chroma_sd (a*/b* differences between crowns, i.e. species colour). Everything else fixed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from ..evaluation.reference import evaluate_against_masks
from ..evaluation.unsupervised import global_score
from ..types.fusion import FusionMethod
from ..types.mask_config import MaskConfig
from ..types.slic_params import SlicInput, SlicParams
from .cache import StageCache
from .common import EXPERIMENTS_DIR, Context
from .config import FusionConfig, PipelineConfig
from .report import Report, gallery, line_plot
from .runner import Job, run_jobs, segmentation_job_metrics, write_manifest
from .stages import StagePipeline
from .synthetic import CanopySpec, make_canopy, realized_valley

NAME = "e0_synthetic"
SIZE = 384
DEPTHS = (0.0, 3.0, 6.0, 10.0, 15.0, 20.0)
STEPS = (0.0, 6.0)
CHROMAS = (0.0, 3.0)
SEEDS = tuple(range(6))
SCALES = (300, 600, 1200, 2400, 4800)
SCALE_DEPTH = 10.0
MIN_DEPTH = 6.0                          # "a visible valley" for the retention rule

MASK = MaskConfig()                      # per-image Otsu: exact on the bimodal synthetic NDVI
SLIC = SlicParams(input=SlicInput.LAB, target_area=600, compactness=10.0, sigma=0.5)


def _f(method: FusionMethod, **params) -> FusionConfig:
    return FusionConfig(method=method, params=params)


METHODS: dict[str, FusionConfig] = {
    "none": _f(FusionMethod.NONE),
    "rag_c2": _f(FusionMethod.RAG_THRESHOLD, color_threshold=2.0),
    "rag_c3": _f(FusionMethod.RAG_THRESHOLD, color_threshold=3.0),
    "rag_c5": _f(FusionMethod.RAG_THRESHOLD, color_threshold=5.0),
    "rag_c10": _f(FusionMethod.RAG_THRESHOLD, color_threshold=10.0),
    "constrained": _f(FusionMethod.CONSTRAINED),
    "boundary_s1.5": _f(FusionMethod.BOUNDARY, valley_sigma=1.5),
    "boundary_s3": _f(FusionMethod.BOUNDARY, valley_sigma=3.0),
    "boundary_s6": _f(FusionMethod.BOUNDARY, valley_sigma=6.0),
    "boundary_v0.5": _f(FusionMethod.BOUNDARY, valley_sigma=3.0, valley_threshold=0.5),
    "boundary_v1": _f(FusionMethod.BOUNDARY, valley_sigma=3.0, valley_threshold=1.0),
    "boundary_v4": _f(FusionMethod.BOUNDARY, valley_sigma=3.0, valley_threshold=4.0),
    "persistence_h0.25": _f(FusionMethod.PERSISTENCE, persistence=0.25),
    "persistence_h0.5": _f(FusionMethod.PERSISTENCE, persistence=0.5),
    "persistence_h0.75": _f(FusionMethod.PERSISTENCE, persistence=0.75),
    "persistence_h1": _f(FusionMethod.PERSISTENCE, persistence=1.0),
    "persistence_h1.5": _f(FusionMethod.PERSISTENCE, persistence=1.5),
    "persistence_h3": _f(FusionMethod.PERSISTENCE, persistence=3.0),
    "persistence_h6": _f(FusionMethod.PERSISTENCE, persistence=6.0),
    "persistence_h10": _f(FusionMethod.PERSISTENCE, persistence=10.0),
    "maxcov": _f(FusionMethod.MAXCOV),
}
FAMILY = {name: name.split("_")[0] for name in METHODS}

HYPOTHESES = [
    "H0.1 Os métodos baseados em vale (boundary, persistence) melhoram com a profundidade do vale "
    "entre copas (inclinação do IoU por L* > 0); os baseados só em cor (rag, constrained, maxcov) "
    "não dependem dela.",
    "H0.2 Degraus de brilho entre copas vizinhas prejudicam mais o boundary que o persistence, "
    "porque o boundary mede o vale relativo à menor das duas copas e funde degraus primeiro.",
    "H0.3 Sem vale e sem diferença de cor entre copas (profundidade 0, chroma_sd 0, sem degraus), "
    "nenhum método supera 'none': não há informação na imagem para separar copas encostadas.",
    "H0.4 Pelo menos uma métrica sem GT ordena as segmentações de uma cena como o IoU verdadeiro, "
    "tanto entre métodos de fusão quanto entre escalas do SLIC.",
]

DECISION_RULE = (
    f"Um método de fusão segue para o E4 se, nas cenas com vale programado ≥ {MIN_DEPTH:g} L*, o "
    "melhor IoU médio por copa for maior que o de 'none', com IC 95% bootstrap da diferença pareada "
    "(por cena) acima de 0. Uma métrica sem GT é usada como critério no E2–E4 somente se a "
    "correlação de Spearman média dentro da cena com o melhor IoU tiver |ρ| ≥ 0,4 no sentido esperado "
    "e IC 95% que não contenha 0; entre métodos de fusão (E0a), onde o número de segmentos não é "
    "fixado pelo desenho, exige-se também correlação parcial dado o número de segmentos no sentido "
    "esperado com IC 95% sem 0 (a métrica precisa dizer algo além da contagem). O E3 usa as métricas "
    "válidas entre escalas (E0b); o E4, as válidas entre métodos de fusão. "
    "Se nenhuma métrica passar, o E2–E4 decide por critérios de forma e estabilidade, e o texto "
    "declara essa limitação."
)

EXPECTED_SIGN = {                         # sign of the correlation with the true IoU if the metric works
    "global_score": -1, "weighted_variance": -1, "morans_i": -1, "ev_lab": +1, "local_variance": -1,
    "boundary_contrast": +1, "solidity_weighted": +1, "pct_area_irregular": -1,
}
DIAGNOSTIC = ("n_segments",)              # reported for comparison, never a criterion


# ── samples and metrics ───────────────────────────────────────────────────────

def synthetic_samples(depths=None, steps=None, chromas=None, seeds=None, size=None):
    """Every (sample, descriptors) of the grid; None = the module-level grid (read at call time)."""
    depths = DEPTHS if depths is None else depths
    steps = STEPS if steps is None else steps
    chromas = CHROMAS if chromas is None else chromas
    seeds = SEEDS if seeds is None else seeds
    size = SIZE if size is None else size
    out = []
    for depth in depths:
        for step in steps:
            for chroma in chromas:
                for seed in seeds:
                    spec = CanopySpec(size=size, valley_depth=depth, brightness_sd=step,
                                      chroma_sd=chroma, seed=seed)
                    scene = make_canopy(spec)
                    sample = scene.as_sample(f"syn/{spec.tag}", f"d{depth:g}_b{step:g}_c{chroma:g}")
                    out.append((sample, {"valley_depth": depth, "brightness_sd": step,
                                         "chroma_sd": chroma, "seed": seed,
                                         "valley_realized": round(realized_valley(scene), 2)}))
    return out


def synthetic_job_metrics(pipe: StagePipeline, job: Job, stage) -> dict:
    out = segmentation_job_metrics(pipe, job, stage)
    ref = evaluate_against_masks(stage.arrays["labels"], job.sample.load_reference(), iou_min=0.5)
    return out | {f"gt_{k}": v for k, v in ref.items()}


# ── analysis ──────────────────────────────────────────────────────────────────

def _mean_ci(values: np.ndarray, n_boot: int = 5000, seed: int = 0) -> tuple[float, float, float]:
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    boots = values[rng.integers(0, values.size, (n_boot, values.size))].mean(axis=1)
    return float(values.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def _depth_slope(sub: pd.DataFrame, y: str = "gt_best_iou_mean") -> tuple[float, float, float]:
    """Slope of y vs programmed valley depth within each scene family (same step, chroma and seed),
    mean and bootstrap CI over families."""
    slopes = [np.polyfit(g["valley_depth"], g[y], 1)[0]
              for _, g in sub.groupby(["brightness_sd", "chroma_sd", "seed"]) if g["valley_depth"].nunique() > 1]
    return _mean_ci(np.array(slopes)) if slopes else (np.nan, np.nan, np.nan)


def retention_table(df: pd.DataFrame, min_depth: float = MIN_DEPTH) -> pd.DataFrame:
    sub = df[df["valley_depth"] >= min_depth]
    wide = sub.pivot_table(index="image", columns="config", values="gt_best_iou_mean")
    rows = []
    for m in wide.columns:
        if m == "none":
            continue
        mean, lo, hi = _mean_ci((wide[m] - wide["none"]).to_numpy())
        slope = _depth_slope(df[df["config"] == m])
        rows.append({"method": m, "iou": wide[m].mean(), "iou_minus_none": mean, "ci95_low": lo,
                     "ci95_high": hi, "slope_per_L": slope[0], "slope_ci95_low": slope[1],
                     "slope_ci95_high": slope[2], "retained": bool(lo > 0)})
    return pd.DataFrame(rows).set_index("method").sort_values("iou_minus_none", ascending=False)


def factor_effects(df: pd.DataFrame, factor: str, min_depth: float = MIN_DEPTH) -> pd.DataFrame:
    """Mean paired IoU change of every method when `factor` goes from its lowest to its highest
    level (same depth, seed and other factor), bootstrap CI over the pairs."""
    sub = df[df["valley_depth"] >= min_depth]
    levels = sorted(sub[factor].unique())
    if len(levels) < 2:
        return pd.DataFrame()
    keys = [k for k in ("valley_depth", "brightness_sd", "chroma_sd", "seed", "config") if k != factor]
    wide = sub.pivot_table(index=keys, columns=factor, values="gt_best_iou_mean")
    diff = (wide[levels[-1]] - wide[levels[0]]).rename("d").reset_index()
    rows = {m: _mean_ci(g["d"].to_numpy()) for m, g in diff.groupby("config")}
    label = f"Δ IoU {factor} {levels[0]:g}→{levels[-1]:g}"
    return pd.DataFrame(rows, index=[label, f"{label} ci95_low", f"{label} ci95_high"]).T


def no_information_check(df: pd.DataFrame) -> pd.DataFrame:
    """H0.3: scenes with no valley, no steps and no colour differences."""
    sub = df[(df["valley_depth"] == 0) & (df["brightness_sd"] == 0) & (df["chroma_sd"] == 0)]
    if sub.empty:
        return pd.DataFrame()
    wide = sub.pivot_table(index="image", columns="config", values="gt_best_iou_mean")
    rows = {m: _mean_ci((wide[m] - wide["none"]).to_numpy()) for m in wide.columns if m != "none"}
    return pd.DataFrame(rows, index=["iou_minus_none", "ci95_low", "ci95_high"]).T.sort_values("iou_minus_none")


def _partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """Spearman correlation of x and y controlling for z (Pearson of rank residuals)."""
    rx, ry, rz = (stats.rankdata(v) for v in (x, y, z))
    A = np.column_stack([np.ones_like(rz), rz])
    ex = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    ey = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    den = np.sqrt((ex ** 2).sum() * (ey ** 2).sum())
    return float((ex * ey).sum() / den) if den > 1e-12 else np.nan


def metric_validity(df: pd.DataFrame, target: str = "gt_best_iou_mean", min_rows: int = 4,
                    require_partial: bool = False) -> pd.DataFrame:
    """Within-scene Spearman (and partial Spearman given n_segments) of each measure with the true
    IoU; mean and bootstrap CI over scenes. Rows where the measure is undefined are dropped.
    require_partial: the partial correlation must also have the expected sign with a CI excluding 0
    (used across fusion methods, where the segment count is free and confounds every measure)."""
    rows = []
    for metric in [*EXPECTED_SIGN, *DIAGNOSTIC]:
        if metric not in df:
            continue
        rhos, partial = [], []
        for _, g in df.groupby("image"):
            g = g[list(dict.fromkeys([metric, target, "n_segments"]))]
            g = g.replace([np.inf, -np.inf], np.nan).dropna()
            if len(g) < min_rows or g[metric].nunique() < 2 or g[target].nunique() < 2:
                continue
            rhos.append(stats.spearmanr(g[metric], g[target]).statistic)
            if metric != "n_segments" and g["n_segments"].nunique() > 2:
                partial.append(_partial_spearman(g[metric].to_numpy(), g[target].to_numpy(),
                                                 g["n_segments"].to_numpy()))
        if not rhos:
            continue
        mean, lo, hi = _mean_ci(np.array(rhos))
        sign = EXPECTED_SIGN.get(metric, 0)
        ok = bool(sign != 0 and sign * mean >= 0.4 and (lo > 0 if sign > 0 else hi < 0))
        p_mean, p_lo, p_hi = _mean_ci(np.array(partial)) if partial else (np.nan,) * 3
        if require_partial:
            ok = ok and bool(np.isfinite(p_mean) and (p_lo > 0 if sign > 0 else p_hi < 0))
        rows.append({"metric": metric, "expected_sign": sign, "mean_rho": mean, "ci95_low": lo,
                     "ci95_high": hi, "partial_rho_given_n": p_mean, "partial_ci95_low": p_lo,
                     "partial_ci95_high": p_hi, "n_scenes": len(rhos), "valid": ok})
    columns = ["metric", "expected_sign", "mean_rho", "ci95_low", "ci95_high", "partial_rho_given_n",
               "partial_ci95_low", "partial_ci95_high", "n_scenes", "valid"]
    return pd.DataFrame(rows, columns=columns).set_index("metric")


def validity_both(fusion: pd.DataFrame, scales: pd.DataFrame) -> pd.DataFrame:
    a, b = metric_validity(fusion, require_partial=True), metric_validity(scales)
    keep = ["mean_rho", "ci95_low", "ci95_high", "partial_rho_given_n", "partial_ci95_low",
            "partial_ci95_high", "n_scenes", "valid"]
    both = a[keep].join(b[keep], lsuffix="_fusion", rsuffix="_scale", how="outer")
    both["valid"] = (both["valid_fusion"].astype("boolean").fillna(False)
                     & both["valid_scale"].astype("boolean").fillna(False))
    return both


# ── run / report ──────────────────────────────────────────────────────────────

def configs() -> dict[str, PipelineConfig]:
    return {k: PipelineConfig(mask=MASK, slic=SLIC, fusion=f) for k, f in METHODS.items()}


def run(ctx: Context) -> tuple[pd.DataFrame, pd.DataFrame]:
    samples = synthetic_samples()
    jobs = [Job(s, name, cfg, "fusion", "test", extra)
            for s, extra in samples for name, cfg in configs().items()]
    df = run_jobs(jobs, ctx.cache_dir, synthetic_job_metrics, ctx.n_jobs, desc="E0a fusion")
    df["family"] = df["config"].map(FAMILY)
    df["global_score"] = global_score(df)

    scale_samples = synthetic_samples(depths=(SCALE_DEPTH,), steps=(0.0,))
    scale_jobs = [Job(s, f"area_{a}", PipelineConfig(mask=MASK, slic=SLIC.model_copy(update={"target_area": a})),
                      "superpixels", "test", extra | {"target_area": a})
                  for s, extra in scale_samples for a in SCALES]
    scales = run_jobs(scale_jobs, ctx.cache_dir, synthetic_job_metrics, ctx.n_jobs, desc="E0b scales")
    scales["global_score"] = global_score(scales)

    ctx.save(df, "metrics_fusion.csv")
    ctx.save(scales, "metrics_scale.csv")
    write_manifest(ctx.out_dir, NAME, HYPOTHESES, DECISION_RULE, configs(),
                   [s for s, _ in samples], {s.id: "test" for s, _ in samples},
                   extra={"depths": DEPTHS, "steps": STEPS, "chromas": CHROMAS, "seeds": SEEDS,
                          "size": SIZE, "scales": SCALES, "scale_depth": SCALE_DEPTH})
    return df, scales


def report(ctx: Context, df: pd.DataFrame | None = None, scales: pd.DataFrame | None = None) -> Report:
    df = ctx.load("metrics_fusion.csv") if df is None else df
    scales = ctx.load("metrics_scale.csv") if scales is None else scales
    if "family" not in df:
        df["family"] = df["config"].map(lambda c: str(c).split("_")[0])
    n_crowns = df.loc[df["config"] == "none", "gt_n_reference"].mean()
    rep = Report("E0 — Verificação em dossel sintético", ctx.out_dir / "report.html",
                 f"{df['image'].nunique()} cenas {SIZE}×{SIZE} px (≈{n_crowns:.0f} copas cada), "
                 f"{df['config'].nunique()} configurações de fusão sobre o mesmo SLIC (LAB, área-alvo "
                 f"{SLIC.target_area} px). IoU = melhor IoU de cada copa verdadeira com algum "
                 "segmento, média sobre as copas da cena.")
    rep.heading("Hipóteses (registradas antes da execução)").bullets(HYPOTHESES)
    rep.heading("Regra de decisão").text(DECISION_RULE, box=True)

    # E0a
    retention = retention_table(df)
    ctx.save(retention.reset_index(), "retention.csv")
    rep.heading("E0a — Métodos de fusão")
    rep.table(retention, f"Cenas com vale ≥ {MIN_DEPTH:g} L*: IoU médio, diferença pareada para 'none' "
              "(IC 95% bootstrap por cena) e inclinação do IoU por L* de vale (IC 95% sobre famílias "
              "de cenas). 'retained' aplica a regra de decisão.")
    effects = pd.concat([factor_effects(df, "brightness_sd"), factor_effects(df, "chroma_sd")], axis=1)
    if not effects.empty:
        ctx.save(effects.reset_index(names="config"), "factor_effects.csv")
        rep.table(effects, "Efeito pareado dos degraus de brilho e da diferença de cor entre copas "
                  f"no IoU, cenas com vale ≥ {MIN_DEPTH:g} L* (H0.2)")
    nocheck = no_information_check(df)
    if not nocheck.empty:
        rep.table(nocheck, "H0.3 — cenas sem vale, sem degraus e sem diferença de cor: IoU − IoU(none). "
                  f"O gradiente de iluminação dentro de cada copa (±{CanopySpec().illumination:g} L*) "
                  "permanece nessas cenas e cria um pico de L* por copa.")
    groups = {"cor (rag, constrained, maxcov)": ["rag", "constrained", "maxcov"],
              "boundary": ["boundary"], "persistence": ["persistence"]}
    for title, fams in groups.items():
        sub = df[df["family"].isin([*fams, "none"])]
        rep.figure(line_plot(sub, "valley_depth", "gt_best_iou_mean", "config", band=False,
                             title=f"Melhor IoU por copa vs profundidade do vale — {title}",
                             xlabel="profundidade do vale programada (L*)", ylabel="IoU médio por copa"))
    rep.figure(line_plot(df, "valley_depth", "gt_under_segmentation", "family", band=False,
                         title="Subsegmentação (fração de segmentos que cobrem ≥ 2 copas), por família",
                         xlabel="profundidade do vale (L*)", ylabel="fração"))
    realized = df.groupby("valley_depth")["valley_realized"].agg(["mean", "min", "max"])
    rep.table(realized, "Vale efetivamente visível após a suavização σ=3 (L*), por profundidade programada")
    counts = df.groupby("config")[["n_segments", "gt_under_segmentation", "gt_over_segmentation"]].median()
    rep.table(counts, f"Mediana do número de segmentos (≈{n_crowns:.0f} copas por cena), sub e "
              "sobressegmentação")

    # E0b
    both = validity_both(df, scales)
    ctx.save(both.reset_index(), "metric_validity.csv")
    rep.heading("E0b — Validade das métricas sem GT")
    rep.table(both, "Spearman médio dentro da cena entre a métrica e o melhor IoU verdadeiro, e o "
              "parcial dado o número de segmentos; 'valid' = passa nos dois contextos (métodos de "
              "fusão e escalas do SLIC). n_segments é diagnóstico, nunca critério.")
    for y, label in (("gt_best_iou_mean", "IoU verdadeiro"), ("global_score", "Global Score (menor = melhor)"),
                     ("ev_lab", "variância explicada (LAB)"), ("boundary_contrast", "contraste de borda")):
        rep.figure(line_plot(scales, "target_area", y, "chroma_sd", logx=True, title=f"Escala do SLIC: {label}",
                             xlabel="área-alvo do superpixel (px)", ylabel=label))

    best = retention.assign(family=retention.index.map(FAMILY)).groupby("family")["iou"].idxmax()
    _gallery(ctx, rep, ["none", *[best[f] for f in ("rag", "constrained", "boundary", "persistence", "maxcov")
                                  if f in best]])
    rep.write()
    return rep


def _gallery(ctx: Context, rep: Report, cols: list[str]) -> None:
    pipe = StagePipeline(StageCache(ctx.cache_dir))
    cols = [c for c in cols if c in METHODS]
    chroma = max(CHROMAS)
    rows, panels = [], {}
    for depth in (DEPTHS[0], DEPTHS[len(DEPTHS) // 2], DEPTHS[-1]):
        (sample, _), = synthetic_samples(depths=(float(depth),), steps=(max(STEPS),), chromas=(chroma,), seeds=(SEEDS[0],))
        name = f"vale {depth:g} L*"
        rows.append((name, sample.rgb_unit()))
        panels[(name, "GT")] = sample.load_reference()
        for c in cols:
            panels[(name, c)] = pipe.fusion(sample, configs()[c]).arrays["labels"]
    rep.heading("Exemplos").figure(
        gallery(rows, ["GT", *cols], panels, f"Seed {SEEDS[0]}, degraus sd={max(STEPS):g} L*, chroma_sd={chroma:g}"),
        "Contornos dos segmentos sobre o RGB; GT = copas verdadeiras; em cada família, o parâmetro "
        "de maior IoU")


def context(n_jobs: int = 1, out_dir=None, cache_dir=None) -> Context:
    kw = {"cache_dir": cache_dir} if cache_dir else {}
    return Context(NAME, [], {}, n_jobs, out_dir or EXPERIMENTS_DIR / NAME, **kw)
