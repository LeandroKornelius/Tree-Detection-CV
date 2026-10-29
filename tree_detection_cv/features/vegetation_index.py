"""
RGB-only vegetation indices.

The Watershed and SLIC pipelines are built around a single-band "vegetation index"
raster (higher values = more vegetation) that gets thresholded into a mask via
`compute_vegetation_mask`. That raster is normally NDVI, computed from a near-infrared
band. When only RGB imagery is available (no NIR band), NGRDI, VARI or the Excess
Green index (ExG) are drop-in substitutes for the same slot: they can be passed
anywhere an index raster is expected (`compute_vegetation_mask`, `segment_watershed`,
`segment_slic`), or computed on the fly by `resolve_index_raster`.
"""

from collections.abc import Callable
import numpy as np
from pydantic import ConfigDict, validate_call

from ..types.vegetation_index import VegetationIndex

# VARI is treated as undefined (set to 0) where |G + R - B| is below this fraction of R + G + B
VARI_MIN_RELATIVE_DENOMINATOR = 0.05


def _split_rgb(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns the R, G, B channels of `rgb` as float32 arrays."""
    rgb = np.squeeze(rgb)
    if rgb.ndim != 3 or rgb.shape[-1] < 3:
        raise ValueError(f"Expected an RGB image with a trailing 3-channel axis, got shape {rgb.shape}")

    float_rgb = rgb[..., :3].astype(np.float32)
    return float_rgb[..., 0], float_rgb[..., 1], float_rgb[..., 2]


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def compute_ngrdi(rgb: np.ndarray) -> np.ndarray:
    """
    Computes the Normalized Green-Red Difference Index (NGRDI) from an RGB image.

    NGRDI = (G - R) / (G + R) (Tucker, 1979): a visible-light analogue of NDVI, with the
    green reflected by vegetation in place of NIR. Values lie in [-1, 1].

    Pixels where G + R == 0 are assigned 0 to avoid a division by zero.
    """
    r, g, _ = _split_rgb(rgb)
    denominator = g + r
    ngrdi = np.divide(g - r, denominator, out=np.zeros_like(g), where=denominator > 0)
    return ngrdi.astype(np.float32)


@validate_call(config=ConfigDict(arbitrary_types_allowed=True))
def compute_vari(rgb: np.ndarray) -> np.ndarray:
    """
    Computes the Visible Atmospherically Resistant Index (VARI) from an RGB image.

    VARI = (G - R) / (G + R - B) (Gitelson et al., 2002): adds the blue band to
    compensate for atmospheric and illumination effects.

    The denominator can approach zero (e.g. bluish pixels), where a tiny G - R becomes
    an extreme value: (100, 101, 200) would score 1.0, as much as dense vegetation.
    Pixels whose |denominator| is below VARI_MIN_RELATIVE_DENOMINATOR of their
    brightness (R + G + B) are assigned 0, and the result is clipped to [-1, 1].
    """
    r, g, b = _split_rgb(rgb)
    denominator = g + r - b
    stable = np.abs(denominator) >= VARI_MIN_RELATIVE_DENOMINATOR * (r + g + b)
    vari = np.divide(g - r, denominator, out=np.zeros_like(g), where=stable & (denominator != 0))
    return np.clip(vari, -1.0, 1.0).astype(np.float32)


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
    float_rgb = np.stack(_split_rgb(rgb), axis=-1)
    total = float_rgb.sum(axis=-1, keepdims=True)
    chromatic = np.divide(
        float_rgb, total, out=np.zeros_like(float_rgb), where=total > 0
    )

    r, g, b = chromatic[..., 0], chromatic[..., 1], chromatic[..., 2]
    exg = 2.0 * g - r - b
    return exg.astype(np.float32)


# Indices computed directly from the RGB image (NDVI instead needs its paired raster)
RGB_INDEX_FUNCTIONS: dict[VegetationIndex, Callable[[np.ndarray], np.ndarray]] = {
    VegetationIndex.NGRDI: compute_ngrdi,
    VegetationIndex.VARI: compute_vari,
    VegetationIndex.EXG: compute_exg,
}


def resolve_index_raster(
    rgb: np.ndarray,
    index_raster: np.ndarray | None,
    index: VegetationIndex,
) -> np.ndarray:
    """
    Returns the single-band raster for `index`.

    A precomputed `index_raster` is used as-is. Otherwise RGB-only indices
    (NGRDI, VARI, ExG) are computed from `rgb`; NDVI needs a NIR band, so its
    raster must always be provided.
    """
    if index_raster is not None:
        return index_raster

    if not index.is_rgb_only:
        raise ValueError(f"{index.value} cannot be computed from RGB; pass its raster in `index_raster`.")

    return RGB_INDEX_FUNCTIONS[index](rgb)
