"""
E5 — stability of the selected pipeline and of its alternatives.

Without ground truth, a defensible pipeline must at least be stable: small changes of the input
that do not change the scene should not change the segmentation much. Measured on the TEST images:

    perturbations   RGB brightness x0.9 and x1.1, Gaussian noise sigma 2 and 5 DN (0-255), and
                    the multispectral registration switched off (rasters left as delivered);
    pipelines       SELECTED (mask, SLIC, fusion from selections.py) and the four alternatives
                    (one stage changed each: mask, SLIC input, SLIC scale, fusion);
    measures        normalised variation of information (NVI, Meila 2007) between the labels of
                    the original and of the perturbed image, at the superpixel and fusion stages;
                    mask IoU; relative change of the number of segments.

Yardstick: the NVI between the selected pipeline and each alternative on the unperturbed images,
i.e. how much the design choices themselves change the result. A perturbation whose effect is
of the same order as a design choice means the choice is not distinguishable from noise.

When the selected mask is a dataset-level threshold, the threshold is recomputed leaving each
scene type out (the images of that scene do not take part in their own threshold): the change of
threshold and the mask IoU measure how transductive the pooled threshold is.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from ..evaluation.unsupervised import mask_iou, variation_of_information
from .common import (Context, manifest_configs, numeric_summary, one_per_scene, resolve_mask,
                     stage_gallery, standard_header)
from .config import PipelineConfig
from .perturb import perturb
from .report import Report
from .runner import Job, run_jobs, write_manifest
from .samples import Sample
from .selections import (FUSION_ALTERNATIVE, MASK_ALTERNATIVE, SELECTED_FUSION, SELECTED_MASK,
                         SELECTED_SLIC, SLIC_INPUT_ALTERNATIVE, SLIC_SCALE_ALTERNATIVE, PooledMask)
from .splits import TEST
from .stages import StagePipeline

NAME = "e5_stability"
PERTURBATIONS = (("brightness", 0.9), ("brightness", 1.1), ("noise", 2.0), ("noise", 5.0),
                 ("no_registration", 0.0))

HYPOTHESES = [
    "H5.1 A NVI causada por ±10% de brilho e por ruído de 2–5 DN é menor que a NVI entre o pipeline "
    "selecionado e qualquer alternativa: as escolhas dos experimentos E1–E4 são distinguíveis do ruído.",
    "H5.2 Desligar o registro muda a máscara NDVI e os superpixels sobretudo nas bordas: mask IoU "
    "alto (> 0,95), mas NVI de fusão maior que a das perturbações de brilho.",
    "H5.3 O limiar do conjunto muda pouco quando a cena da imagem fica de fora do seu cálculo "
    "(|Δlimiar| pequeno, mask IoU > 0,95): o limiar não depende da imagem que segmenta.",
]
DECISION_RULE = (
    "Para cada perturbação, o pipeline selecionado é declarado estável se a NVI mediana de fusão nas "
    "imagens de TESTE for menor que a NVI mediana entre o selecionado e a alternativa mais próxima. "
    "Se uma alternativa for mais estável que o selecionado em todas as perturbações (NVI mediana "
    "menor), o texto discute a troca; a seleção não é alterada automaticamente."
)


def pipelines(ctx: Context) -> dict[str, PipelineConfig]:
    mask = resolve_mask(SELECTED_MASK, ctx.samples)
    sel = PipelineConfig(mask=mask, slic=SELECTED_SLIC, fusion=SELECTED_FUSION)
    out = {
        "selected": sel,
        "alt_mask": sel.with_(mask=resolve_mask(MASK_ALTERNATIVE, ctx.samples)),
        "alt_slic_input": sel.with_(slic=SLIC_INPUT_ALTERNATIVE),
        "alt_slic_scale": sel.with_(slic=SLIC_SCALE_ALTERNATIVE),
        "alt_fusion": sel.with_(fusion=FUSION_ALTERNATIVE),
    }
    unique: dict[str, PipelineConfig] = {}
    for k, v in out.items():                     # an alternative equal to the selection is dropped
        if all(v != u for u in unique.values()):
            unique[k] = v
    return unique


def perturbed(sample: Sample, kind: str, value: float) -> Sample:
    if kind == "no_registration":
        return replace(sample, shifts=(), registration=())
    return perturb(sample, kind, value, seed=0)


def stability_metrics(pipe: StagePipeline, job: Job, stage) -> dict:
    kind, value = job.extra["perturbation"], job.extra["value"]
    other = perturbed(job.sample, kind, value)
    cfg = job.config
    m0, m1 = pipe.mask(job.sample, cfg.mask).arrays["mask"], pipe.mask(other, cfg.mask).arrays["mask"]
    s0, s1 = pipe.superpixels(job.sample, cfg).arrays["labels"], pipe.superpixels(other, cfg).arrays["labels"]
    f0, f1 = stage.arrays["labels"], pipe.fusion(other, cfg).arrays["labels"]
    n0, n1 = len(np.unique(f0[f0 > 0])), len(np.unique(f1[f1 > 0]))
    return {"mask_iou": mask_iou(m0, m1),
            "nvi_superpixels": variation_of_information(s0, s1)["nvi"],
            "nvi_fusion": variation_of_information(f0, f1)["nvi"],
            "n_change": (n1 - n0) / n0 if n0 else np.nan}


def choice_metrics(pipe: StagePipeline, job: Job, stage) -> dict:
    """NVI between the selected pipeline and the alternative of the job, unperturbed."""
    ref = pipe.fusion(job.sample, job.extra["reference"]).arrays["labels"]
    return {"nvi_fusion": variation_of_information(ref, stage.arrays["labels"])["nvi"]}


def loso_threshold(ctx: Context) -> pd.DataFrame:
    """Leave-one-scene-out pooled threshold, for the selected mask or, when the selection is a
    per-image threshold, for the alternative (whichever is a PooledMask; none -> empty)."""
    choice = next((m for m in (SELECTED_MASK, MASK_ALTERNATIVE) if isinstance(m, PooledMask)), None)
    if choice is None:
        return pd.DataFrame()
    full = resolve_mask(choice, ctx.samples)
    pipe = StagePipeline(None)
    rows = []
    for scene in sorted({s.scene_type for s in ctx.samples}, key=str):
        inside = [s for s in ctx.samples if s.scene_type == scene]
        outside = [s for s in ctx.samples if s.scene_type != scene]
        if not outside:
            continue
        loso = resolve_mask(choice, outside)
        for s in inside:
            a = pipe.mask(s, full).arrays["mask"]
            b = pipe.mask(s, loso).arrays["mask"]
            rows.append({"image": s.id, "scene": scene,
                         "mask": "selected" if choice is SELECTED_MASK else "alternative",
                         "threshold_all": full.fixed_threshold,
                         "threshold_loso": loso.fixed_threshold,
                         "delta": loso.fixed_threshold - full.fixed_threshold,
                         "mask_iou": mask_iou(a, b), "vegetation_fraction_all": float(a.mean()),
                         "vegetation_fraction_loso": float(b.mean())})
    return pd.DataFrame(rows)


def run(ctx: Context) -> pd.DataFrame:
    cfgs = pipelines(ctx)
    test = [s for s in ctx.samples if ctx.split[s.id] == TEST] or ctx.samples
    jobs = [Job(s, n, c, "fusion", TEST, {"perturbation": k, "value": v})
            for s in test for n, c in cfgs.items() for k, v in PERTURBATIONS
            if not (k == "no_registration" and not s.shifts)]
    df = run_jobs(jobs, ctx.cache_dir, stability_metrics, ctx.n_jobs, desc="E5 perturbations")
    df["perturbation_label"] = df["perturbation"] + np.where(df["perturbation"] == "no_registration", "",
                                                             "=" + df["value"].astype(str))
    choice_jobs = [Job(s, n, c, "fusion", TEST, {"reference": cfgs["selected"]})
                   for s in test for n, c in cfgs.items() if n != "selected"]
    choices = run_jobs(choice_jobs, ctx.cache_dir, choice_metrics, ctx.n_jobs, desc="E5 choices")
    choices = choices.drop(columns=["reference"], errors="ignore")
    ctx.save(df)
    ctx.save(choices, "choice_distance.csv")
    loso = loso_threshold(ctx)
    if not loso.empty:
        ctx.save(loso, "pooled_threshold_loso.csv")
    write_manifest(ctx.out_dir, NAME, HYPOTHESES, DECISION_RULE, cfgs, ctx.samples, ctx.split,
                   extra={"perturbations": PERTURBATIONS})
    return df


def report(ctx: Context, df: pd.DataFrame | None = None) -> Report:
    df = ctx.load() if df is None else df
    choices = ctx.load("choice_distance.csv")
    rep = Report("E5 — Estabilidade", ctx.out_dir / "report.html",
                 f"{df['config'].nunique()} pipelines × {df['image'].nunique()} imagens de teste × "
                 f"{df['perturbation_label'].nunique()} perturbações")
    standard_header(rep, ctx, HYPOTHESES, DECISION_RULE)

    yard = choices.groupby("config")["nvi_fusion"].median().rename("NVI selecionado↔alternativa")
    nearest = float(yard.min()) if len(yard) else np.nan
    rep.heading("Régua: quanto as escolhas mudam o resultado")
    rep.table(yard.to_frame(), "NVI mediana de fusão entre o selecionado e cada alternativa (imagens sem perturbação)")

    rep.heading("Efeito das perturbações")
    med = df.pivot_table(index="perturbation_label", columns="config", values="nvi_fusion", aggfunc="median")
    rep.table(med, "NVI mediana de fusão (original ↔ perturbada)")
    if "selected" in med:
        verdict = pd.DataFrame({"NVI selecionado": med["selected"],
                                "régua (alternativa mais próxima)": nearest,
                                "estável": (med["selected"] < nearest) | (med["selected"] == 0)})
        rep.table(verdict, "Regra de decisão")
        more_stable = [c for c in med.columns if c != "selected" and (med[c] < med["selected"]).all()]
        if more_stable:
            rep.text(f"Alternativas mais estáveis que o selecionado em todas as perturbações: "
                     f"{', '.join(more_stable)} — discutir no texto.", box=True)
    rep.table(numeric_summary(df.assign(scene=df["perturbation_label"]),
                              ["mask_iou", "nvi_superpixels", "nvi_fusion", "n_change"], split=None),
              "Mediana [Q1–Q3] por perturbação e pipeline")

    loso_path = ctx.out_dir / "pooled_threshold_loso.csv"
    if loso_path.exists():
        rep.heading("H5.3 — Limiar do conjunto sem a própria cena")
        rep.table(pd.read_csv(loso_path).set_index("image"), "Limiar com todas as imagens vs sem a cena da imagem")

    cfgs = manifest_configs(ctx)
    test = [s for s in ctx.samples if ctx.split[s.id] == TEST] or ctx.samples
    imgs = one_per_scene(test, 2)
    rep.heading("Exemplo").figure(stage_gallery(imgs, {"original": cfgs["selected"]}, "fusion",
                                                ctx.cache_dir, "Pipeline selecionado (original)"))
    perturbed_imgs = [perturbed(s, "brightness", 1.1) for s in imgs]
    rep.figure(stage_gallery(perturbed_imgs, {"brilho ×1.1": cfgs["selected"]}, "fusion", ctx.cache_dir,
                             "Pipeline selecionado com brilho ×1,1"))
    rep.write()
    return rep
