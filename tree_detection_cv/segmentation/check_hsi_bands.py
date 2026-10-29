"""
Finds the red and NIR bands of a NEON hyperspectral tile that has no wavelength metadata, from
the shape of the vegetation spectrum itself:

    red  = band of minimum reflectance in the chlorophyll absorption well (~670 nm), searched
           before the red edge
    edge = band of the steepest rise of the spectrum (the red edge, ~700-730 nm)
    NIR  = first band after the edge that reaches 95 % of the NIR plateau (~780-860 nm)

Vegetation pixels are those whose spectrum rises the most across the edge (top 20 %).
Prints the bands and, as a sanity check, the wavelengths they would have on NEON's usual grid
(380 nm + 5 nm per band, when the first bands were not removed).

Usage:
    python -m tree_detection_cv.segmentation.check_hsi_bands data/external/idtrees/train/RemoteSensing/HSI/MLBS_1.tif
"""

from __future__ import annotations

import sys

import numpy as np


def find_bands(cube: np.ndarray) -> dict:
    """cube: (bands, H, W). Returns 1-based red, edge and nir bands and the mean spectrum."""
    b = cube.reshape(cube.shape[0], -1).astype(np.float64)
    b = b[:, np.isfinite(b).all(axis=0) & (b.max(axis=0) > 0)]
    n = b.shape[0]
    first = max(1, n // 8)                 # skip the noisy first bands
    upto = min(n, n // 2)                  # the red edge lies in the first half of 380-2510 nm
    rise = np.diff(b[first:upto], axis=0)  # per pixel
    veg = rise.max(axis=0) >= np.quantile(rise.max(axis=0), 0.8)
    spec = b[:, veg].mean(axis=1)
    d = np.diff(spec[first:upto])
    edge = first + int(np.argmax(d))       # index i: steepest step between bands i and i+1
    red = first + int(np.argmin(spec[first:edge + 1]))
    # plateau window: ~200 nm after the edge (40 bands), before the noisy water-vapour bands
    plateau = spec[edge + 1:min(upto, edge + 41)]
    target = 0.95 * np.percentile(plateau, 90)
    first_ok = edge + 1 + int(np.argmax(plateau >= target))
    nir = min(max(first_ok, red + 39), edge + len(plateau))  # ~860 nm when red is ~665 nm
    return {"red": red + 1, "edge": edge + 1, "nir": nir + 1, "n_bands": n, "spectrum": spec}


def main(path: str) -> None:
    import rasterio

    with rasterio.open(path) as src:
        cube = src.read()
    r = find_bands(cube)
    nm = lambda k: 380 + 5 * (k - 1)
    print(f"{path}: {r['n_bands']} bands")
    print(f"  red  = band {r['red']:>3}  (~{nm(r['red'])} nm on the 380 + 5 nm grid; expected ~650-680)")
    print(f"  edge = band {r['edge']:>3}  (~{nm(r['edge'])} nm; expected ~700-730)")
    print(f"  NIR  = band {r['nir']:>3}  (~{nm(r['nir'])} nm; expected ~780-870)")
    s = r["spectrum"]
    lo, hi = max(0, r["red"] - 6), min(len(s), r["nir"] + 4)
    print("  mean vegetation spectrum around the edge (band: value):")
    print("   " + "  ".join(f"{k + 1}:{s[k]:.0f}" for k in range(lo, hi)))
    print(f"\nUse: --hsi-red-band {r['red']} --hsi-nir-band {r['nir']}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m tree_detection_cv.segmentation.check_hsi_bands <HSI tile .tif> [...]")
    for p in sys.argv[1:]:
        main(p)