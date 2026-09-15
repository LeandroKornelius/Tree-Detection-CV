"""
RGB-only vegetation indices.

The Watershed and SLIC pipelines are built around a single-band "vegetation index"
raster (higher values = more vegetation) that gets thresholded into a mask via
`compute_ndvi_mask`. That raster is normally NDVI, computed from a near-infrared
band. When only RGB imagery is available (no NIR band), the Excess Green index
(ExG) is a drop-in substitute for the same slot: it can be passed anywhere an
NDVI raster is expected (`compute_ndvi_mask`, `segment_watershed`, `segment_slic`).
"""

from __future__ import annotations

import numpy as np
from pydantic import ConfigDict, validate_call


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def compute_exg(rgb: np.ndarray) -> np.ndarray:
    """
    Computes the Excess Green (ExG) vegetation index from an RGB image.

    ExG = 2g - r - b, computed on normalized chromatic coordinates
    r = R/(R+G+B), g = G/(R+G+B), b = B/(R+G+B) (Woebbecke et al., 1995).
    Values run roughly from -1 (bare soil/rock) to 2 (dense vegetation).

    Black pixels (R+G+B == 0) are assigned a chromaticity of 0 to avoid a
    division by zero.
    """
    rgb = np.squeeze(rgb)
    if rgb.ndim != 3 or rgb.shape[-1] < 3:
        raise ValueError(f"Expected an RGB image with a trailing 3-channel axis, got shape {rgb.shape}")

    float_rgb = rgb[..., :3].astype(np.float32)
    total = float_rgb.sum(axis=-1, keepdims=True)
    chromatic = np.divide(
        float_rgb, total, out=np.zeros_like(float_rgb), where=total > 0
    )

    r, g, b = chromatic[..., 0], chromatic[..., 1], chromatic[..., 2]
    exg = 2.0 * g - r - b
    return exg.astype(np.float32)
