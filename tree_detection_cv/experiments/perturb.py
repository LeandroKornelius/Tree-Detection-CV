"""
Input perturbations for the stability experiment (E5).

A perturbed sample is a new Sample whose RGB loader applies the perturbation; its id (and so every
cache key) records it. The paired rasters and the registration shifts are kept: the experiment
measures how much the segmentation changes when the RGB changes slightly, not the registration.
"""

from __future__ import annotations

from dataclasses import replace
from functools import partial

import numpy as np

from .samples import Sample

KINDS = ("brightness", "noise")


def _perturbed_rgb(load, kind: str, value: float, seed: int) -> np.ndarray:
    raw = np.asarray(load())
    rgb = raw.astype(np.float32)
    top = 255.0 if np.issubdtype(raw.dtype, np.integer) or rgb.max() > 1 else 1.0
    if kind == "brightness":
        out = rgb * value
    elif kind == "noise":
        out = rgb + np.random.default_rng(seed).normal(0.0, value * top / 255.0, rgb.shape)
    else:
        raise ValueError(f"unknown perturbation {kind!r} (use {KINDS})")
    out = np.clip(out, 0, top)
    return np.round(out).astype(np.uint8) if top == 255.0 else out.astype(np.float32)


def perturb(sample: Sample, kind: str, value: float, seed: int = 0) -> Sample:
    """
    brightness: RGB multiplied by `value` (e.g. 0.9, 1.1), clipped;
    noise     : additive Gaussian noise, sigma = `value` digital numbers (0-255 scale).
    """
    if kind not in KINDS:
        raise ValueError(f"unknown perturbation {kind!r} (use {KINDS})")
    return replace(sample, id=f"{sample.id}~{kind}={value:g}~seed={seed}",
                   load_rgb=partial(_perturbed_rgb, sample.load_rgb, kind, float(value), seed))
