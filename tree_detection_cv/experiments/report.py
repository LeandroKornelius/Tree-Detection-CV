"""
Self-contained HTML report of one experiment (tables + figures embedded as PNG), so it can be
opened offline, archived, or attached to the monograph.

    rep = Report("E3 — superpixel scale", "reports/experiments/e3/report.html")
    rep.text("Hypotheses ...")
    rep.table(df, "Global Score per scene")
    rep.figure(fig, "GS vs target area")
    rep.write()
"""

from __future__ import annotations

import base64
from html import escape
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_CSS = """
:root { --bg:#fff; --fg:#1d1d1f; --muted:#666; --line:#ddd; --head:#f4f4f6; }
@media (prefers-color-scheme: dark) { :root { --bg:#151517; --fg:#e8e8ea; --muted:#9a9aa0; --line:#333; --head:#202024; } }
body { background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif; margin:0 auto;
       max-width:1180px; padding:24px 16px 64px; }
h1 { font-size:26px; margin:0 0 4px; } h2 { font-size:19px; margin:32px 0 8px; border-bottom:1px solid var(--line); }
p, li { max-width:900px; } .muted { color:var(--muted); font-size:13px; }
table { border-collapse:collapse; font-size:13px; margin:8px 0 4px; display:block; overflow-x:auto; }
th, td { border:1px solid var(--line); padding:4px 8px; text-align:right; white-space:nowrap; }
th { background:var(--head); } td:first-child, th:first-child { text-align:left; }
figure { margin:12px 0 20px; } figure img { max-width:100%; height:auto; border:1px solid var(--line); }
figcaption { color:var(--muted); font-size:13px; }
.box { border-left:3px solid #4b8; padding:4px 12px; background:var(--head); }
"""


def fig_to_data_uri(fig: Figure, dpi: int = 110) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class Report:
    def __init__(self, title: str, path: str | Path, subtitle: str = "") -> None:
        self.title, self.path, self.parts = title, Path(path), []
        if subtitle:
            self.parts.append(f'<p class="muted">{escape(subtitle)}</p>')

    def heading(self, text: str) -> "Report":
        self.parts.append(f"<h2>{escape(text)}</h2>")
        return self

    def text(self, text: str, box: bool = False) -> "Report":
        paras = "".join(f"<p>{escape(p.strip())}</p>" for p in text.strip().split("\n\n") if p.strip())
        self.parts.append(f'<div class="box">{paras}</div>' if box else paras)
        return self

    def bullets(self, items: list[str]) -> "Report":
        self.parts.append("<ul>" + "".join(f"<li>{escape(i)}</li>" for i in items) + "</ul>")
        return self

    def table(self, df: pd.DataFrame, caption: str = "", floatfmt: str = "{:.4g}") -> "Report":
        html = df.to_html(float_format=lambda v: floatfmt.format(v), border=0, na_rep="—")
        cap = f'<p class="muted">{escape(caption)}</p>' if caption else ""
        self.parts.append(cap + html)
        return self

    def figure(self, fig: Figure, caption: str = "") -> "Report":
        self.parts.append(f'<figure><img src="{fig_to_data_uri(fig)}" alt="{escape(caption)}">'
                          f"<figcaption>{escape(caption)}</figcaption></figure>")
        return self

    def write(self) -> Path:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        html = (f'<!doctype html><html lang="pt-BR"><head><meta charset="utf-8">'
                f'<meta name="viewport" content="width=device-width,initial-scale=1">'
                f"<title>{escape(self.title)}</title><style>{_CSS}</style></head>"
                f"<body><h1>{escape(self.title)}</h1>{''.join(self.parts)}</body></html>")
        self.path.write_text(html, encoding="utf-8")
        return self.path


# ── figure helpers ────────────────────────────────────────────────────────────

def internal_boundaries(labels: np.ndarray) -> np.ndarray:
    """Pixels on a boundary between two SEGMENTS (both labels > 0). Edges against the background
    (label 0: soil and the many small holes of the mask) are left out, so the drawing shows how
    the vegetation was split, not the mask outline."""
    b = np.zeros(labels.shape, bool)
    for a, c, sa, sc in ((labels[:, :-1], labels[:, 1:], np.s_[:, :-1], np.s_[:, 1:]),
                         (labels[:-1, :], labels[1:, :], np.s_[:-1, :], np.s_[1:, :])):
        d = (a != c) & (a > 0) & (c > 0)
        b[sa] |= d
        b[sc] |= d
    return b


def outer_boundaries(labels: np.ndarray, max_hole_area: int = 500) -> np.ndarray:
    """Outline of the labelled area after filling holes up to `max_hole_area` px, so an isolated
    segment (or crown) gets its contour drawn but the many small holes of the mask do not."""
    from scipy import ndimage as ndi
    from skimage.morphology import remove_small_holes

    support = remove_small_holes(labels > 0, max_size=max_hole_area)
    return support & ~ndi.binary_erosion(support)


def overlay(rgb_unit: np.ndarray, labels: np.ndarray, color=(1.0, 0.1, 0.9),
            thickness: int = 2) -> np.ndarray:
    """RGB with every segment outlined (boundaries between segments + outer contour, small mask
    holes ignored); the background is dimmed."""
    from scipy import ndimage as ndi

    out = np.clip(rgb_unit, 0, 1).copy()
    out[labels == 0] *= 0.45
    b = internal_boundaries(labels) | outer_boundaries(labels)
    if thickness > 1:
        b = ndi.binary_dilation(b, iterations=thickness - 1)
    out[b] = color
    return out


def gallery(rows: list[tuple[str, np.ndarray]], columns: list[str],
            panels: dict[tuple[str, str], np.ndarray], title: str = "", size: float = 3.6) -> Figure:
    """Grid image x configuration. `rows` = [(row name, rgb)], panels[(row, col)] = labels or mask."""
    fig, axes = plt.subplots(len(rows), len(columns), figsize=(size * len(columns), size * len(rows)),
                             squeeze=False)
    for i, (rname, rgb) in enumerate(rows):
        for j, cname in enumerate(columns):
            ax = axes[i, j]
            ax.set_axis_off()
            arr = panels.get((rname, cname))
            if arr is None:
                continue
            if arr.dtype == bool:
                shown = np.clip(rgb, 0, 1) * np.where(arr, 1.0, 0.25)[..., None]
            else:
                shown = overlay(rgb, arr)
            ax.imshow(shown)
            if i == 0:
                ax.set_title(cname, fontsize=9)
            if j == 0:
                ax.text(-0.02, 0.5, rname, transform=ax.transAxes, rotation=90, ha="right",
                        va="center", fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    return fig


def line_plot(df: pd.DataFrame, x: str, y: str, hue: str, title: str = "", xlabel: str = "",
              ylabel: str = "", band: bool = True, logx: bool = False) -> Figure:
    """Mean of y vs x per hue, with the interquartile band over images."""
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, g in df.groupby(hue, sort=True):
        s = g.groupby(x)[y]
        mean, q1, q3 = s.mean(), s.quantile(0.25), s.quantile(0.75)
        ax.plot(mean.index, mean.values, marker="o", ms=3, label=str(name))
        if band:
            ax.fill_between(mean.index, q1.values, q3.values, alpha=0.15)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    return fig
