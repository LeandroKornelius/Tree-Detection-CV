"""
Command line of the experiments.

    python -m tree_detection_cv.experiments list
    python -m tree_detection_cv.experiments run e0 --n-jobs 4
    python -m tree_detection_cv.experiments run e1 e2 --n-jobs 4 [--limit 6] [--no-register]
    python -m tree_detection_cv.experiments run all --n-jobs 4
    python -m tree_detection_cv.experiments report e3

Each experiment writes to reports/experiments/<name>/: metrics CSVs, manifest.json (hypotheses,
decision rule, configurations, images and split, registration shifts, versions, git commit) and
report.html (self-contained). Stage results are cached in data/interim/experiment_cache, so a
rerun, or a later experiment that reuses a stage, only computes what changed.

Order matters: each experiment reads the choices of the previous ones from
experiments/selections.py. After reading a report, copy its recommendation there.
"""

from __future__ import annotations

from pathlib import Path
import time

from loguru import logger
import typer

from . import e0_synthetic, e1_mask, e1b_rgb_fallback, e2_slic_input, e3_scale, e4_fusion, e5_stability, e6_oam_tcd
from .common import CACHE_DIR, EXPERIMENTS_DIR, Context, dataset_context

EXPERIMENTS = {"e0": e0_synthetic, "e1": e1_mask, "e1b": e1b_rgb_fallback, "e2": e2_slic_input, "e3": e3_scale,
               "e4": e4_fusion, "e5": e5_stability, "e6": e6_oam_tcd}

app = typer.Typer(add_completion=False, help=__doc__)


def _names(names: list[str]) -> list[str]:
    if "all" in names:                       # e6 needs the external OAM-TCD tiles: never implied
        return [n for n in EXPERIMENTS if n != "e6"]
    unknown = [n for n in names if n not in EXPERIMENTS]
    if unknown:
        raise typer.BadParameter(f"unknown experiment(s) {unknown}; use {list(EXPERIMENTS)} or all")
    return sorted(set(names), key=list(EXPERIMENTS).index)


def _context(name: str, n_jobs: int, register: bool, limit: int | None, dataset_dir: Path | None,
             manifest: Path | None, out_root: Path | None, cache_dir: Path | None,
             oam_dir: Path | None = None) -> Context:
    module = EXPERIMENTS[name]
    out_dir = (out_root or EXPERIMENTS_DIR) / module.NAME
    if name == "e0":
        return e0_synthetic.context(n_jobs, out_dir, cache_dir)
    if name == "e6":
        return e6_oam_tcd.context(n_jobs, out_dir, cache_dir, oam_dir, limit)
    return dataset_context(module.NAME, n_jobs=n_jobs, register=register, limit=limit,
                           dataset_dir=dataset_dir, manifest_path=manifest, out_dir=out_dir,
                           cache_dir=cache_dir)


@app.command("list")
def list_() -> None:
    """Experiments and their question."""
    for key, module in EXPERIMENTS.items():
        first = (module.__doc__ or "").strip().splitlines()[0]
        typer.echo(f"{key}  {module.NAME:<16} {first}")


@app.command()
def run(
    names: list[str] = typer.Argument(..., help="e0 ... e5, or all"),
    n_jobs: int = typer.Option(1, "--n-jobs", "-j", help="worker processes"),
    limit: int | None = typer.Option(None, help="only the first N images (quick check)"),
    register: bool = typer.Option(True, "--register/--no-register", help="RGB<->multispectral registration"),
    report: bool = typer.Option(True, "--report/--no-report", help="write report.html after running"),
    dataset_dir: Path | None = typer.Option(None, help="default: config dataset directory"),
    manifest: Path | None = typer.Option(None, help="default: the dataset manifest.csv"),
    out_root: Path | None = typer.Option(None, help=f"default: {EXPERIMENTS_DIR}"),
    cache_dir: Path | None = typer.Option(None, help=f"default: {CACHE_DIR}"),
    oam_dir: Path | None = typer.Option(None, help="e6 only: OAM-TCD folder (default data/external/oam_tcd)"),
) -> None:
    """Runs the experiments (and writes their reports)."""
    for name in _names(names):
        module = EXPERIMENTS[name]
        t0 = time.perf_counter()
        ctx = _context(name, n_jobs, register, limit, dataset_dir, manifest, out_root, cache_dir, oam_dir)
        module.run(ctx)
        if report:
            path = module.report(ctx).path
            logger.success(f"{module.NAME}: {path}")
        logger.info(f"{module.NAME} done in {time.perf_counter() - t0:.0f} s")


@app.command("report")
def report_(
    names: list[str] = typer.Argument(..., help="e0 ... e5, or all"),
    register: bool = typer.Option(True, "--register/--no-register"),
    limit: int | None = typer.Option(None),
    dataset_dir: Path | None = typer.Option(None),
    manifest: Path | None = typer.Option(None),
    out_root: Path | None = typer.Option(None),
    cache_dir: Path | None = typer.Option(None),
    oam_dir: Path | None = typer.Option(None),
) -> None:
    """Rewrites report.html from the saved CSVs (no recomputation; galleries use the cache)."""
    for name in _names(names):
        module = EXPERIMENTS[name]
        ctx = _context(name, 1, register, limit, dataset_dir, manifest, out_root, cache_dir, oam_dir)
        logger.success(f"{module.NAME}: {module.report(ctx).path}")


if __name__ == "__main__":
    app()
