"""
Shared pieces of the experiments: context (paths, samples, split), resolving the selections,
pre-registered recommendation rules and the standard report sections.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger
import numpy as np
import pandas as pd

from ..config import INTERIM_DATA_DIR, REPORTS_DIR
from ..features.vegetation_mask import pooled_threshold
from ..types.mask_config import MaskConfig
from .config import FusionConfig, PipelineConfig
from .report import Report
from .samples import Sample, samples_from_dataset
from .selections import MaskChoice, PooledMask
from .splits import CALIBRATION, TEST, assign_split

EXPERIMENTS_DIR = REPORTS_DIR / "experiments"
CACHE_DIR = INTERIM_DATA_DIR / "experiment_cache"


@dataclass
class Context:
    name: str
    samples: list[Sample]
    split: dict[str, str]
    n_jobs: int = 1
    out_dir: Path = field(default=None)  # type: ignore[assignment]
    cache_dir: Path = CACHE_DIR

    def __post_init__(self) -> None:
        if self.out_dir is None:
            self.out_dir = EXPERIMENTS_DIR / self.name
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def subset(self, which: str) -> list[Sample]:
        return [s for s in self.samples if self.split.get(s.id) == which]

    @property
    def calibration(self) -> list[Sample]:
        return self.subset(CALIBRATION)

    @property
    def test(self) -> list[Sample]:
        return self.subset(TEST)

    def save(self, df: pd.DataFrame, name: str = "metrics.csv") -> Path:
        path = self.out_dir / name
        df.to_csv(path, index=False)
        logger.success(f"{len(df)} rows -> {path}")
        return path

    def load(self, name: str = "metrics.csv") -> pd.DataFrame:
        return pd.read_csv(self.out_dir / name)


def dataset_context(name: str, n_jobs: int = 1, register: bool = True, limit: int | None = None,
                    dataset_dir=None, manifest_path=None, n_calibration_per_scene: int = 1,
                    seed: int = 0, out_dir: Path | None = None, cache_dir: Path | None = None) -> Context:
    """Manifest images, registered, with the deterministic calibration/test split."""
    from itertools import islice

    from .cache import StageCache

    stream = samples_from_dataset(dataset_dir=dataset_dir, manifest_path=manifest_path,
                                  register=register, cache=StageCache(cache_dir or CACHE_DIR))
    samples = list(islice(stream, limit) if limit else stream)
    split = assign_split(samples, n_calibration_per_scene, seed)
    logger.info(f"{name}: {len(samples)} images, {sum(v == CALIBRATION for v in split.values())} "
                f"for calibration, registration={'on' if register else 'off'}")
    return Context(name, samples, split, n_jobs, out_dir, cache_dir or CACHE_DIR)


# ── selections ────────────────────────────────────────────────────────────────

def resolve_mask(choice: MaskChoice, samples: list[Sample]) -> MaskConfig:
    """MaskConfig of a selection; a PooledMask becomes kind='fixed' with the pooled threshold."""
    if isinstance(choice, MaskConfig):
        return choice
    if isinstance(choice, PooledMask):
        quota = -(-2_000_000 // max(len(samples), 1))
        t = pooled_threshold((s.vegetation_index(choice.index) for s in samples), choice.method,
                             per_raster=quota)
        return MaskConfig(kind="fixed", index=choice.index, fixed_threshold=round(t, 6),
                          min_object_size=choice.min_object_size, closing_radius=choice.closing_radius,
                          label=f"pooled {choice.method.value} over {len(samples)} images")
    raise TypeError(type(choice))


def pipeline(mask: MaskConfig, slic, fusion: FusionConfig | None = None) -> PipelineConfig:
    return PipelineConfig(mask=mask, slic=slic, fusion=fusion or FusionConfig())


# ── pre-registered recommendation ─────────────────────────────────────────────

def mean_rank(df: pd.DataFrame, criteria: dict[str, bool], split: str = CALIBRATION,
              block: str = "image", treatment: str = "config") -> pd.DataFrame:
    """
    Mean rank of every configuration over the images of `split`, for each criterion
    (criterion -> True when higher is better), and their average ("mean_rank", lower = better).
    Ranks are computed within each image, so scenes with different absolute levels weigh the same.
    """
    sub = df[df["split"] == split] if split else df
    out = {}
    for metric, higher_better in criteria.items():
        ranks = sub.groupby(block)[metric].rank(ascending=not higher_better, method="average")
        out[f"rank_{metric}"] = ranks.groupby(sub[treatment]).mean()
    table = pd.DataFrame(out)
    table["mean_rank"] = table.mean(axis=1)
    return table.sort_values("mean_rank")


def recommendation_text(table: pd.DataFrame, rule: str) -> str:
    best = table.index[0]
    return (f"Regra pré-registrada: {rule}\n\nRecomendação nas imagens de CALIBRAÇÃO: {best} "
            f"(rank médio {table['mean_rank'].iloc[0]:.2f}). Copie a configuração correspondente para "
            f"experiments/selections.py, ou justifique outra escolha no texto.")


def standard_header(rep: Report, ctx: Context, hypotheses: list[str], rule: str) -> None:
    rep.heading("Hipóteses (registradas antes da execução)").bullets(hypotheses)
    rep.heading("Regra de decisão").text(rule, box=True)
    scenes = pd.Series({s.id: s.scene_type for s in ctx.samples})
    split = pd.Series(ctx.split)
    counts = pd.crosstab(scenes, split.reindex(scenes.index)).rename_axis("cena").rename_axis(None, axis=1)
    rep.heading("Imagens").table(counts, "Imagens por cena e conjunto (calibração escolhe, teste reporta)")
    rows = []
    for s in ctx.samples:
        row = {"imagem": s.id, "cena": s.scene_type}
        for index, shift in s.registration:
            row[f"{index} dy, dx"] = f"{shift.dy:+.1f}, {shift.dx:+.1f}"
            row[f"{index} por"] = shift.chosen_by
            row[f"{index} ganho"] = round(shift.gain, 4)
        if len(row) > 2:
            rows.append(row)
    if rows:
        rep.table(pd.DataFrame(rows).set_index("imagem"),
                  "Registro RGB↔multiespectral aplicado (data.registration): deslocamento em px, proxy "
                  "escolhido ('none' = raster mantido) e ganho de correlação sobre o deslocamento zero")


def numeric_summary(df: pd.DataFrame, metrics: list[str], split: str = TEST,
                    by: tuple[str, ...] = ("scene", "config")) -> pd.DataFrame:
    """Median [q1-q3] per scene and configuration over the images of `split`, as text cells."""
    sub = df[df["split"] == split] if split else df
    g = sub.groupby(list(by))
    cells = {}
    for m in metrics:
        med, q1, q3 = g[m].median(), g[m].quantile(0.25), g[m].quantile(0.75)
        cells[m] = [f"{a:.3g} [{b:.3g}–{c:.3g}]" if np.isfinite(a) else "—" for a, b, c in zip(med, q1, q3)]
    return pd.DataFrame(cells, index=med.index)


# ── results of E0 used downstream ─────────────────────────────────────────────

E0_DIR = EXPERIMENTS_DIR / "e0_synthetic"


def e0_valid_metrics(context: str = "both", e0_dir: Path | None = None) -> list[str] | None:
    """Reference-free measures that passed E0b in `context` ("fusion", "scale" or "both");
    None when E0 has not been run (callers then state that the criterion is unvalidated)."""
    path = (e0_dir or E0_DIR) / "metric_validity.csv"
    if not path.exists():
        return None
    table = pd.read_csv(path).set_index("metric")
    col = "valid" if context == "both" else f"valid_{context}"
    flags = table[col].astype(str).str.lower().eq("true") if col in table else pd.Series(False, table.index)
    return [m for m in table.index[flags] if m != "n_segments"]


def e0_retention(e0_dir: Path | None = None) -> pd.DataFrame | None:
    path = (e0_dir or E0_DIR) / "retention.csv"
    return pd.read_csv(path).set_index("method") if path.exists() else None


def e0_note(e0_dir: Path | None = None) -> str:
    valid = e0_valid_metrics("both", e0_dir)
    if valid is None:
        return ("E0 não foi executado: nenhuma métrica sem GT foi validada; os critérios abaixo são "
                "hipóteses de trabalho.")
    fusion, scale = e0_valid_metrics("fusion", e0_dir), e0_valid_metrics("scale", e0_dir)
    return (f"Validação no E0 — entre métodos de fusão: {', '.join(fusion) or 'nenhuma'}; entre "
            f"escalas do SLIC: {', '.join(scale) or 'nenhuma'}; nos dois: {', '.join(valid) or 'nenhuma'}.")


# ── comparisons on the test images ────────────────────────────────────────────

def test_comparison(df: pd.DataFrame, metrics: dict[str, bool], reference: str,
                    configs: list[str] | None = None, split: str = TEST) -> pd.DataFrame:
    """Friedman over `configs` and Wilcoxon (Holm) of each config against `reference`, per metric,
    on the images of `split`. `metrics`: name -> higher is better (only for the 'better' column)."""
    from .stats import friedman, pairwise_wilcoxon

    sub = df[df["split"] == split] if split else df
    if configs is not None:
        sub = sub[sub["config"].isin(configs)]
    rows = []
    for metric, higher in metrics.items():
        if metric not in sub or sub[metric].notna().sum() == 0:
            continue
        fr = friedman(sub, metric)
        pw = pairwise_wilcoxon(sub, metric, reference=reference)
        for _, r in pw.iterrows():
            better = (r["median_diff"] > 0) == higher if r["median_diff"] != 0 else None
            rows.append({"metric": metric, "config": r["a"], "vs": r["b"], "n": r["n"],
                         "median_diff": r["median_diff"], "ci95_low": r["ci95_low"],
                         "ci95_high": r["ci95_high"], "rank_biserial": r["rank_biserial"],
                         "p_holm": r["p_holm"], "better_than_ref": better,
                         "friedman_p": fr["p"], "kendall_w": fr["kendall_w"]})
    return pd.DataFrame(rows).set_index(["metric", "config"]) if rows else pd.DataFrame()


# ── figures of real images ────────────────────────────────────────────────────

def crop_window(shape: tuple[int, ...], size: int = 900, where: tuple[float, float] = (0.5, 0.5)):
    """Slices of a size x size window centred at the relative position `where`."""
    h, w = shape[:2]
    sy, sx = min(size, h), min(size, w)
    y0 = int(np.clip(where[0] * h - sy / 2, 0, h - sy))
    x0 = int(np.clip(where[1] * w - sx / 2, 0, w - sx))
    return np.s_[y0:y0 + sy, x0:x0 + sx]


def one_per_scene(samples: list[Sample], max_images: int = 4) -> list[Sample]:
    """First sample of each scene type (in id order), at most `max_images`."""
    seen, out = set(), []
    for s in sorted(samples, key=lambda s: s.id):
        if s.scene_type not in seen:
            seen.add(s.scene_type)
            out.append(s)
    return out[:max_images]


def stage_gallery(samples: list[Sample], columns: dict[str, PipelineConfig], stage: str,
                  cache_dir: Path, title: str, size: int = 450):
    """Grid image x configuration of a stage ('mask', 'superpixels' or 'fusion'), on a crop of
    every image (whole images at report resolution would hide the segment boundaries)."""
    from .cache import StageCache
    from .report import gallery
    from .stages import StagePipeline

    pipe = StagePipeline(StageCache(cache_dir))
    rows, panels = [], {}
    for s in samples:
        rgb = s.rgb_unit()
        win = crop_window(rgb.shape, size)
        name = f"{s.id} ({s.scene_type})"
        rows.append((name, rgb[win]))
        for cname, cfg in columns.items():
            if stage == "mask":
                arr = pipe.mask(s, cfg.mask).arrays["mask"]
            elif stage == "superpixels":
                arr = pipe.superpixels(s, cfg).arrays["labels"]
            else:
                arr = pipe.fusion(s, cfg).arrays["labels"]
            panels[(name, cname)] = arr[win]
    return gallery(rows, list(columns), panels, title)


def manifest_configs(ctx: Context) -> dict[str, PipelineConfig]:
    """Configurations exactly as run (from manifest.json), so a report never re-derives them
    (a pooled threshold, say) and always describes what produced its numbers."""
    import json

    manifest = json.loads((ctx.out_dir / "manifest.json").read_text(encoding="utf-8"))
    return {k: PipelineConfig.model_validate(v) for k, v in manifest["configs"].items()}
