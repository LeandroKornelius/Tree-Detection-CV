"""
Dataset diagnostics. Run BEFORE any experiment that uses NDVI/NDRE.

    python -m tree_detection_cv.data.diagnose            # manifest images
    python -m tree_detection_cv.data.diagnose --all      # every image on disk

For every RGB image and its paired NDVI/NDRE raster:
  * raster layout: bands, dtype, shape vs RGB. A 3-band raster is a colourized export, not an index;
  * value range. The pipeline maps uint8 linearly to [-1, 1] (features.ndvi_mask). That mapping is
    an ASSUMPTION about the drone export: if (nearly) every image spans exactly 0..255, the export
    was most likely stretched per image, and fixed thresholds such as the physical NDVI cut T = 0
    (features.crown_mask) are meaningless;
  * RGB <-> NDVI/NDRE registration (data.registration): candidate shifts from two RGB proxies
    (ExG, NGRDI), chosen by the correlation gain. The pipeline applies the chosen shift, so a
    shift is not a problem; it is reported in the `<index>_shift_*` columns. It becomes a problem
    only when the two proxies disagree by > 2 px and the gain is small (< 0.005): the estimate is
    then unreliable and the image should be inspected.

Expected behaviour: one log line per image, a CSV (data/interim/diagnose/rasters.csv) and a final
summary listing every problem found. "No problems found" means the NDVI/NDRE experiments can run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from skimage.registration import phase_cross_correlation

from ..features.vegetation_index import compute_exg
from .registration import estimate_shift

FULL_RANGE_FRACTION = 0.9
"""Flag the uint8 encoding when at least this fraction of images spans exactly 0..255."""

UNRELIABLE_DISAGREEMENT_PX = 2.0
UNRELIABLE_GAIN = 0.005


def raster_layout(raw: np.ndarray) -> dict:
    """Bands, dtype and raw value range of a paired raster, before any conversion."""
    a = np.asarray(raw)
    squeezed = np.squeeze(a)
    bands = 1 if squeezed.ndim == 2 else (squeezed.shape[-1] if squeezed.ndim == 3 else -1)
    finite = a[np.isfinite(a)] if np.issubdtype(a.dtype, np.floating) else a
    return {"bands": bands, "dtype": str(a.dtype), "shape": squeezed.shape[:2],
            "raw_min": float(finite.min()), "raw_max": float(finite.max())}


def registration_shift(rgb: np.ndarray, ndvi_physical: np.ndarray) -> tuple[float, float]:
    """(dy, dx) in px that aligns NDVI to the RGB, from phase correlation of ExG and NDVI."""
    def z(v: np.ndarray) -> np.ndarray:
        v = np.nan_to_num(v.astype(np.float64))
        return (v - v.mean()) / (v.std() + 1e-12)

    shift, _, _ = phase_cross_correlation(z(compute_exg(rgb)), z(ndvi_physical),
                                          upsample_factor=10, normalization=None)
    return float(shift[0]), float(shift[1])


def diagnose_pair(rgb: np.ndarray, raw: np.ndarray | None, name: str) -> dict:
    """Columns `<name>_*` for one paired raster; `<name>_problem` is empty when it is usable."""
    from ..features.ndvi_mask import ensure_ndvi_float32

    if raw is None:
        return {f"{name}_problem": "missing"}
    lay = raster_layout(raw)
    row = {f"{name}_{k}": v for k, v in lay.items() if k != "shape"}
    row[f"{name}_shape_ok"] = tuple(lay["shape"]) == rgb.shape[:2]
    problems = []
    if lay["bands"] != 1:
        problems.append(f"{lay['bands']} bands (colourized export?)")
    if not row[f"{name}_shape_ok"]:
        problems.append(f"shape {lay['shape']} != RGB {rgb.shape[:2]}")
    if not problems:
        try:
            phys = np.squeeze(ensure_ndvi_float32(raw))
        except TypeError as exc:
            problems.append(str(exc))
        else:
            if phys.min() < -1.001 or phys.max() > 1.001:
                problems.append(f"physical range {phys.min():.2f}..{phys.max():.2f} outside [-1, 1]")
            p5, p50, p95 = np.nanpercentile(phys, [5, 50, 95])
            row.update({f"{name}_p05": round(float(p5), 3), f"{name}_p50": round(float(p50), 3),
                        f"{name}_p95": round(float(p95), 3)})
            if not problems:
                s = estimate_shift(rgb, phys)
                row.update({f"{name}_shift_dy": round(s.dy, 2), f"{name}_shift_dx": round(s.dx, 2),
                            f"{name}_shift_by": s.chosen_by, f"{name}_shift_gain": s.gain})
                for proxy in ("exg", "ngrdi"):
                    if proxy in s.candidates:
                        dy, dx, score = s.candidates[proxy]
                        row[f"{name}_cand_{proxy}"] = f"{dy:+.1f},{dx:+.1f} ({score:.3f})"
                c = s.candidates
                if "exg" in c and "ngrdi" in c:
                    gap = float(np.hypot(c["exg"][0] - c["ngrdi"][0], c["exg"][1] - c["ngrdi"][1]))
                    if gap > UNRELIABLE_DISAGREEMENT_PX and s.gain < UNRELIABLE_GAIN:
                        problems.append(f"registration unreliable: proxies disagree by {gap:.1f} px, "
                                        f"gain {s.gain:.4f}")
    row[f"{name}_problem"] = "; ".join(problems)
    return row


def dataset_level_problems(rows: list[dict]) -> list[str]:
    """Problems that only show across images (e.g. per-image stretched uint8 exports)."""
    out = []
    for name in ("ndvi", "ndre"):
        u8 = [r for r in rows if r.get(f"{name}_dtype") == "uint8"]
        if not u8:
            continue
        full = sum(r[f"{name}_raw_min"] == 0 and r[f"{name}_raw_max"] == 255 for r in u8)
        if full / len(u8) >= FULL_RANGE_FRACTION:
            out.append(f"{name.upper()}: {full}/{len(u8)} uint8 rasters span exactly 0..255 -> "
                       "probably stretched per image; the linear [-1, 1] mapping and fixed "
                       "thresholds (T = 0) are not valid for them")
    return out


def _cli():
    import pandas as pd
    from loguru import logger
    import typer

    from ..config import INTERIM_DATA_DIR
    from ..data.dataset import find_paired_record, get_dataset
    from ..types.image_types import ImageTypeEnum, strip_image_type_suffix

    app = typer.Typer()

    @app.command()
    def main(all: bool = typer.Option(False, "--all", help="Every image on disk, not only the manifest."),
             out_dir: Path = typer.Option(INTERIM_DATA_DIR / "diagnose")) -> None:
        rows = []
        for record in get_dataset(image_type=ImageTypeEnum.RGB, manifest_only=not all):
            rgb = record.load()
            row = {"image": strip_image_type_suffix(record.file_name), "scene_type": record.scene_type}
            for name, image_type in (("ndvi", ImageTypeEnum.NDVI), ("ndre", ImageTypeEnum.NDRE)):
                try:
                    raw = find_paired_record(record, image_type).load()
                except FileNotFoundError:
                    raw = None
                row.update(diagnose_pair(rgb, raw, name))
            rows.append(row)
            issues = [row[c] for c in ("ndvi_problem", "ndre_problem") if row.get(c) not in ("", None, "missing")]
            shift = row.get("ndvi_shift_dy"), row.get("ndvi_shift_dx")
            note = f" | NDVI shift {shift[0]:+.2f},{shift[1]:+.2f} px ({row.get('ndvi_shift_by')})" if shift[0] is not None else ""
            logger.info(f"{row['image']}: {'; '.join(issues) or 'ok'}{note}")

        out_dir.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / "rasters.csv", index=False)
        problems = [f"{r['image']} {n.upper()}: {r[f'{n}_problem']}" for r in rows
                    for n in ("ndvi", "ndre") if r.get(f"{n}_problem") not in ("", None, "missing")]
        for n in ("ndvi", "ndre"):
            missing = sum(r.get(f"{n}_problem") == "missing" for r in rows)
            if missing:
                logger.info(f"{n.upper()} missing for {missing}/{len(rows)} images")
        problems += dataset_level_problems(rows)
        for n in ("ndvi", "ndre"):
            if f"{n}_shift_dy" in df:
                shift = np.hypot(df[f"{n}_shift_dy"], df[f"{n}_shift_dx"])
                logger.info(f"RGB<->{n.upper()} shift applied by the pipeline: median {shift.median():.2f} px, "
                            f"max {shift.max():.2f} px, corrected on {(shift > 0).sum()}/{len(df)} images")
        for p in problems:
            logger.warning(p)
        (logger.success if not problems else logger.warning)(
            f"{len(rows)} images, {len(problems)} problem(s). Saved {out_dir / 'rasters.csv'}")

    return app


if __name__ == "__main__":
    _cli()()
