"""
Synthetic canopy scenes with known crowns (tests and experiment E0).

Two generators:
    make_scene   first version, kept for the unit tests. Its shadow is weak (~3 L* after
                 smoothing) and crowns are painted over each other.
    make_canopy  controlled version for E0 (`CanopySpec`): touching crowns without overlap, the
                 valley depth/width at crown borders in L* units, brightness steps between
                 crowns, leaf texture and a sun/shade gradient, all set explicitly.

Each scene has elliptical crowns with irregular borders over soil, with:
  * leaf texture (multi-scale noise) and an illumination gradient across each crown;
  * optionally, a shadow "valley" on each crown's periphery, the cue the BOUNDARY fusion uses;
  * optionally, pairs of touching crowns with the SAME colour and NO shadow between them, the case
    no colour/brightness fusion can split (dense forest).

NDVI/NDRE are generated in physical units and also returned in the drone's uint8 encoding
((v + 1) / 2 * 255). The values are plausible, not calibrated: the scenes verify that each method
does what it claims and that the no-GT metrics track IoU, not real-image performance.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib

import numpy as np
from scipy import ndimage as ndi

from ..types.vegetation_index import VegetationIndex
from .samples import Sample

_GREENS = np.array([[0.20, 0.38, 0.12], [0.28, 0.42, 0.16], [0.16, 0.30, 0.10],
                    [0.32, 0.40, 0.20], [0.22, 0.34, 0.18]], dtype=np.float32)
_SOIL = np.array([0.55, 0.45, 0.35], dtype=np.float32)


@dataclass(frozen=True)
class SyntheticScene:
    rgb: np.ndarray    # (H, W, 3) uint8, as the drone JPG
    ndvi: np.ndarray   # (H, W) float32, physical [-1, 1]
    ndre: np.ndarray   # (H, W) float32, physical [-1, 1]
    gt: np.ndarray     # (H, W) int32, 0 = soil, 1..K = crowns

    @staticmethod
    def encode_uint8(v: np.ndarray) -> np.ndarray:
        return np.round((np.clip(v, -1, 1) + 1) / 2 * 255).astype(np.uint8)

    def as_sample(self, id: str, scene_type: str | None = None, uint8_rasters: bool = True) -> Sample:
        enc = self.encode_uint8 if uint8_rasters else (lambda v: v)
        return Sample.from_arrays(id, self.rgb, {VegetationIndex.NDVI: enc(self.ndvi),
                                                 VegetationIndex.NDRE: enc(self.ndre)}, scene_type,
                                  reference=self.gt)


def _noise(shape, rng, scales=(2, 6, 14), weights=(0.5, 0.3, 0.2)) -> np.ndarray:
    total = np.zeros(shape, np.float32)
    for s, w in zip(scales, weights):
        r = ndi.gaussian_filter(rng.standard_normal(shape).astype(np.float32), s)
        total += w * r / (r.std() + 1e-8)
    return total


def _crown_distance(shape, centre, radii, angle, rng, irregularity=0.12) -> np.ndarray:
    """Normalized distance to the crown centre: < 1 inside the crown."""
    yy, xx = np.mgrid[: shape[0], : shape[1]].astype(np.float32)
    dy, dx = yy - centre[0], xx - centre[1]
    c, s = np.cos(angle), np.sin(angle)
    u, v = (dx * c + dy * s) / radii[1], (-dx * s + dy * c) / radii[0]
    lobes = rng.integers(3, 7)
    border = 1 + irregularity * np.sin(lobes * np.arctan2(v, u) + rng.uniform(0, 2 * np.pi))
    return np.hypot(u, v) / border


def make_scene(size: int = 256, n_crowns: int = 8, shadow: float = 0.35,
               touching_pairs: int = 0, seed: int = 0) -> SyntheticScene:
    """`shadow` in [0, 1] is the depth of the valley on each crown's periphery."""
    rng = np.random.default_rng(seed)
    shape = (size, size)
    rgb = np.broadcast_to(_SOIL, shape + (3,)).copy() * (1 + 0.06 * _noise(shape, rng))[..., None]
    ndvi = 0.15 + 0.04 * _noise(shape, rng)
    ndre = 0.05 + 0.02 * _noise(shape, rng)
    gt = np.zeros(shape, np.int32)
    leaves = _noise(shape, rng, scales=(1, 3), weights=(0.6, 0.4))
    xx = np.mgrid[: shape[0], : shape[1]][1]

    specs = []
    for _ in range(n_crowns):
        r = rng.uniform(0.08, 0.14) * size
        specs.append(dict(centre=rng.uniform(r, size - r, 2), radii=(r, r * rng.uniform(0.8, 1.2)),
                          angle=rng.uniform(0, np.pi), colour=_GREENS[rng.integers(len(_GREENS))]))
    for _ in range(touching_pairs):
        r = 0.11 * size
        c0 = rng.uniform(2 * r, size - 2 * r, 2)
        d = rng.uniform(0, 2 * np.pi)
        colour = _GREENS[rng.integers(len(_GREENS))]
        for c in (c0, c0 + 1.7 * r * np.array([np.sin(d), np.cos(d)])):
            specs.append(dict(centre=c, radii=(r, r), angle=0.0, colour=colour, no_valley=True))

    for k, spec in enumerate(specs, start=1):
        dist = _crown_distance(shape, spec["centre"], spec["radii"], spec["angle"], rng)
        inside = dist < 1
        if not inside.any():
            continue
        light = 1 + 0.18 * (xx - spec["centre"][1]) / spec["radii"][1]
        valley = 0.0 if spec.get("no_valley") else shadow
        periphery = np.clip((dist - 0.75) / 0.25, 0, 1)
        brightness = light * (1 - valley * periphery ** 2) * (1 + 0.12 * leaves)
        colour = spec["colour"] * (1 + 0.05 * rng.standard_normal(3).astype(np.float32))
        rgb[inside] = colour[None, :] * brightness[inside, None]
        ndvi[inside] = 0.72 + 0.05 * leaves[inside] - 0.05 * periphery[inside]
        ndre[inside] = 0.38 + 0.03 * leaves[inside]
        gt[inside] = k

    rgb_u8 = np.round(np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    return SyntheticScene(rgb_u8, np.clip(ndvi, -1, 1).astype(np.float32),
                          np.clip(ndre, -1, 1).astype(np.float32), gt)


# ── controlled generator (E0) ─────────────────────────────────────────────────

@dataclass(frozen=True)
class CanopySpec:
    """Every visual factor of a synthetic canopy, in CIELAB units where it matters."""

    size: int = 384
    crown_radius: tuple[float, float] = (22.0, 40.0)
    """Range of crown radii, px."""
    packing: float = 0.85
    """Centre spacing as a fraction of r_i + r_j: < 1 makes crowns touch (dense canopy)."""
    max_crowns: int = 60
    valley_depth: float = 10.0
    """L* drop at the crown border (towards soil and towards the neighbouring crown)."""
    valley_width: float = 4.0
    """px; the drop decays as exp(-d^2 / (2 w^2)) with the distance d to the crown border."""
    brightness_sd: float = 0.0
    """Standard deviation of the base L* between crowns: brightness steps between neighbours."""
    base_lightness: float = 40.0
    texture: float = 5.0
    """L* standard deviation of the leaf texture."""
    illumination: float = 6.0
    """L* amplitude of the sun/shade gradient across each crown (sun from the left)."""
    chroma_sd: float = 3.0
    """Standard deviation of a*, b* between crowns (species colour differences)."""
    irregularity: float = 0.12
    seed: int = 0

    @property
    def tag(self) -> str:
        """Id for cache keys and tables: the main factors, readable, plus a hash of EVERY field, so
        two specs that differ in anything never share a cache entry."""
        digest = hashlib.sha1(repr(self).encode()).hexdigest()[:8]
        return (f"d{self.valley_depth:g}_b{self.brightness_sd:g}_c{self.chroma_sd:g}"
                f"_s{self.seed}_{digest}")


def _place_crowns(spec: CanopySpec, rng: np.random.Generator) -> list[tuple[float, float, float]]:
    """Rejection sampling of (cy, cx, r) with centre distance >= packing * (r_i + r_j)."""
    crowns: list[tuple[float, float, float]] = []
    lo, hi = spec.crown_radius
    for _ in range(spec.max_crowns * 60):
        if len(crowns) >= spec.max_crowns:
            break
        r = rng.uniform(lo, hi)
        c = rng.uniform(r * 0.5, spec.size - r * 0.5, 2)
        if all(np.hypot(c[0] - y, c[1] - x) >= spec.packing * (r + rr) for y, x, rr in crowns):
            crowns.append((float(c[0]), float(c[1]), float(r)))
    return crowns


def _distance_to_crown_border(gt: np.ndarray) -> np.ndarray:
    """Distance (px) of every crown pixel to the nearest pixel of a different label."""
    border = np.zeros(gt.shape, bool)
    for a, b, sl_a, sl_b in ((gt[:, :-1], gt[:, 1:], np.s_[:, :-1], np.s_[:, 1:]),
                             (gt[:-1, :], gt[1:, :], np.s_[:-1, :], np.s_[1:, :])):
        diff = a != b
        border[sl_a] |= diff
        border[sl_b] |= diff
    return np.where(gt > 0, ndi.distance_transform_edt(~border), 0.0)


def make_canopy(spec: CanopySpec = CanopySpec()) -> SyntheticScene:
    """Synthetic canopy with every factor of `spec` controlled; deterministic for a given spec."""
    from skimage.color import lab2rgb

    rng = np.random.default_rng(spec.seed)
    shape = (spec.size, spec.size)
    yy, xx = np.mgrid[: shape[0], : shape[1]].astype(np.float32)
    crowns = _place_crowns(spec, rng)

    # each pixel goes to the crown with the smallest normalized distance (< 1): touching, no overlap
    best = np.full(shape, np.inf, np.float32)
    gt = np.zeros(shape, np.int32)
    for k, (cy, cx, r) in enumerate(crowns, start=1):
        theta = np.arctan2(yy - cy, xx - cx)
        lobes = rng.integers(3, 7)
        border = 1 + spec.irregularity * np.sin(lobes * theta + rng.uniform(0, 2 * np.pi))
        d = np.hypot(yy - cy, xx - cx) / (r * border)
        take = (d < 1) & (d < best)
        best[take] = d[take]
        gt[take] = k

    dist = _distance_to_crown_border(gt)
    valley = np.exp(-(dist ** 2) / (2 * max(spec.valley_width, 1e-6) ** 2)) * (gt > 0)
    leaves = _noise(shape, rng, scales=(1, 3), weights=(0.6, 0.4))

    L = np.full(shape, 62.0, np.float32) + 3.0 * _noise(shape, rng)       # soil
    a = np.full(shape, 8.0, np.float32) + 1.5 * _noise(shape, rng)
    b = np.full(shape, 22.0, np.float32) + 2.0 * _noise(shape, rng)
    for k, (cy, cx, r) in enumerate(crowns, start=1):
        inside = gt == k
        if not inside.any():
            continue
        base_l = spec.base_lightness + spec.brightness_sd * rng.standard_normal()
        sun = np.clip((cx - xx[inside]) / r, -1, 1)                       # brighter on the left
        L[inside] = base_l + spec.illumination * sun
        a[inside] = -18.0 + spec.chroma_sd * rng.standard_normal()
        b[inside] = 26.0 + spec.chroma_sd * rng.standard_normal()
    crown = gt > 0
    L[crown] += spec.texture * leaves[crown] - spec.valley_depth * valley[crown]
    L = np.clip(L, 2.0, 98.0)

    rgb = np.clip(lab2rgb(np.stack([L, a, b], -1)), 0, 1)
    ndvi = np.where(crown, 0.72 + 0.04 * leaves - 0.06 * valley, 0.15 + 0.04 * _noise(shape, rng))
    ndre = np.where(crown, 0.38 + 0.03 * leaves - 0.03 * valley, 0.05 + 0.02 * _noise(shape, rng))
    return SyntheticScene(np.round(rgb * 255).astype(np.uint8), np.clip(ndvi, -1, 1).astype(np.float32),
                          np.clip(ndre, -1, 1).astype(np.float32), gt)


def realized_valley(scene: SyntheticScene, sigma: float = 3.0, band: tuple[float, float] = (6, 15)) -> float:
    """
    Depth of the crown-to-crown valley actually present after smoothing (what a method can see):
    mean smoothed L* in a band `band` px inside the crowns minus the mean on crown-crown borders.
    NaN when no two crowns touch.
    """
    from skimage.color import rgb2lab

    from ..segmentation.fusion._regions import smooth_within

    gt = scene.gt
    L = smooth_within(rgb2lab(scene.rgb / 255.0)[..., 0], gt > 0, sigma)
    cc = np.zeros(gt.shape, bool)
    for a_, b_, sl in ((gt[:, :-1], gt[:, 1:], np.s_[:, :-1]), (gt[:-1, :], gt[1:, :], np.s_[:-1, :])):
        cc[sl] |= (a_ != b_) & (a_ > 0) & (b_ > 0)
    if not cc.any():
        return float("nan")
    dist = _distance_to_crown_border(gt)
    inner = (gt > 0) & (dist >= band[0]) & (dist < band[1])
    return float(L[inner].mean() - L[cc].mean())
