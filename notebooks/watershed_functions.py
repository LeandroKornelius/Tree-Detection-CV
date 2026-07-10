"""
functions.py — Funções do pipeline Watershed para detecção de copas no Cerrado
TCC 1: Detecção de Espécies Invasoras | UnB/CIC

Conteúdo:
    - I/O: load_rgb, load_ndvi_raw, ndvi_to_float, align_ndvi, load_ndvi
    - Threshold: THRESHOLD_METHODS, compute_threshold, compute_all_thresholds
    - Máscara: build_ndvi_mask, logical_combo
    - Segmentação: run_watershed, segment_watershed
    - Visualização: show_labels, show_boundaries
"""

from functools import reduce
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage import io, transform
from skimage.color import label2rgb, rgb2gray, rgb2hsv
from skimage.feature import peak_local_max
from skimage.filters import (
    threshold_isodata,
    threshold_li,
    threshold_mean,
    threshold_minimum,
    threshold_otsu,
    threshold_triangle,
    threshold_yen,
)
from skimage.segmentation import watershed


# ══════════════════════════════════════════════════════════════════════════════
# I/O
# ══════════════════════════════════════════════════════════════════════════════

def load_rgb(path: Path) -> np.ndarray:
    """Carrega imagem RGB (JPG) como array numpy (uint8)."""
    return io.imread(path)


def load_ndvi_raw(path: Path) -> np.ndarray:
    """Carrega o TIF de NDVI bruto (uint8, [0, 255])."""
    return tifffile.imread(path)


def ndvi_to_float(ndvi_raw: np.ndarray) -> np.ndarray:
    """
    Converte NDVI uint8 [0, 255] para float32 [-1, +1].

    Os TIFs são gerados pelo software do drone com mapeamento linear:
    NDVI_real = (pixel / 255) * 2 - 1. O valor 128 corresponde a NDVI 0.0.
    """
    return (ndvi_raw.astype(np.float32) / 255.0) * 2.0 - 1.0


def align_ndvi(ndvi_float: np.ndarray, target_shape: tuple) -> np.ndarray:
    """Redimensiona o NDVI (bilinear) para casar com o shape (H, W) do RGB."""
    if ndvi_float.shape == target_shape:
        return ndvi_float
    return transform.resize(
        ndvi_float, target_shape,
        order=1, mode="reflect", anti_aliasing=True, preserve_range=True,
    ).astype(np.float32)


def load_ndvi(path: Path, target_shape: tuple) -> np.ndarray:
    """Carrega, converte e alinha o NDVI ao shape do RGB em um único passo."""
    return align_ndvi(ndvi_to_float(load_ndvi_raw(path)), target_shape)


def to_hsv(rgb: np.ndarray) -> np.ndarray:
    """Converte RGB para HSV."""
    return rgb2hsv(rgb)


# ══════════════════════════════════════════════════════════════════════════════
# THRESHOLD
# ══════════════════════════════════════════════════════════════════════════════

THRESHOLD_METHODS = {
    "Isodata":  threshold_isodata,
    "Li":       threshold_li,
    "Mean":     threshold_mean,
    "Minimum":  threshold_minimum,
    "Otsu":     threshold_otsu,
    "Triangle": threshold_triangle,
    "Yen":      threshold_yen,
}


def compute_threshold(array: np.ndarray, method: str, fallback: str = "Otsu") -> tuple:
    """
    Calcula um threshold escalar sobre `array` usando `method`, com fallback seguro.

    Returns:
        (valor, método efetivamente usado) — método difere do pedido quando o
        cálculo original falhou (ex.: threshold_minimum exige histograma bimodal).
    """
    try:
        return float(THRESHOLD_METHODS[method](array)), method
    except Exception as e:
        print(f"AVISO: método '{method}' falhou ({e}) — usando fallback '{fallback}'")
        return float(THRESHOLD_METHODS[fallback](array)), fallback


def compute_all_thresholds(array: np.ndarray,
                           methods: dict = None,
                           fallback: str = "Otsu",
                           percentile: int = None) -> list:
    """
    Calcula todos os thresholds disponíveis sobre `array`.

    Args:
        array      : dados 1D ou ND (achatados internamente pelos algoritmos)
        methods    : dict nome -> função (default: THRESHOLD_METHODS)
        fallback   : método usado quando um algoritmo falha
        percentile : se fornecido, adiciona um threshold de percentil fixo

    Returns:
        Lista de tuplas (rótulo, valor), rótulo marcado com "(fallback_X)"
        quando o algoritmo original falhou.
    """
    methods = methods or THRESHOLD_METHODS
    results = []
    for name, func in methods.items():
        try:
            results.append((name, float(func(array))))
        except Exception as e:
            print(f"  [{name:<10}] FALHOU ({e}) -> fallback {fallback}")
            results.append((f"{name}(fallback_{fallback.lower()})",
                            float(THRESHOLD_METHODS[fallback](array))))
    if percentile is not None:
        results.append((f"percentile_P{percentile}", float(np.percentile(array, percentile))))
    return results


# ══════════════════════════════════════════════════════════════════════════════
# MÁSCARA
# ══════════════════════════════════════════════════════════════════════════════

def build_ndvi_mask(ndvi_float: np.ndarray, threshold: float) -> np.ndarray:
    """Máscara booleana de vegetação: True onde NDVI > threshold."""
    return ndvi_float > threshold


def logical_combo(masks: dict, keys: list, op: str = "and") -> np.ndarray | None:
    """
    Combina máscaras binárias por nome via AND/OR lógico.

    Args:
        masks : dict nome -> máscara booleana (ou None se indisponível)
        keys  : nomes das máscaras a combinar
        op    : 'and' | 'or'

    Returns:
        Máscara combinada, ou None se alguma máscara solicitada for None.
    """
    arrs = [masks.get(k) for k in keys]
    if any(a is None for a in arrs):
        return None
    fn = np.logical_and if op == "and" else np.logical_or
    return reduce(fn, arrs)


# ══════════════════════════════════════════════════════════════════════════════
# SEGMENTAÇÃO
# ══════════════════════════════════════════════════════════════════════════════

def run_watershed(binary_mask: np.ndarray, min_distance: int = 100) -> dict:
    """
    Executa o núcleo do pipeline watershed a partir de uma máscara binária.

    Pipeline: distance_transform_edt -> peak_local_max -> marcadores -> watershed.

    Returns:
        dict com bin, distance, labels, n_segments, n_markers.
    """
    distance = ndi.distance_transform_edt(binary_mask)

    coords = peak_local_max(
        distance, footprint=np.ones((3, 3)),
        labels=binary_mask, min_distance=min_distance,
    )
    markers_mask = np.zeros(distance.shape, dtype=bool)
    markers_mask[tuple(coords.T)] = True
    markers, _ = ndi.label(markers_mask)

    labels = watershed(-distance, markers, mask=binary_mask)

    return {
        "bin":        binary_mask,
        "distance":   distance,
        "labels":     labels,
        "n_segments": int(labels.max()),
        "n_markers":  len(coords),
    }


def segment_watershed(rgb: np.ndarray,
                      ndvi_float: np.ndarray,
                      ndvi_method: str = "Li",
                      ndvi_fallback: str = "Otsu",
                      ndvi_threshold: float = None,
                      gray_method: str = "Minimum",
                      gray_fallback: str = "Otsu",
                      min_distance: int = 100) -> dict:
    """
    Pipeline completo: máscara NDVI -> grayscale restrito à vegetação ->
    threshold -> binarização (AND com máscara NDVI) -> watershed.

    Args:
        rgb            : imagem RGB (uint8)
        ndvi_float     : NDVI já convertido e alinhado, float [-1, 1]
        ndvi_method    : algoritmo de threshold do NDVI (ignorado se ndvi_threshold for dado)
        ndvi_threshold : valor fixo de threshold do NDVI (sobrepõe ndvi_method)
        gray_method    : algoritmo de threshold do grayscale mascarado
        min_distance   : distância mínima entre marcadores (peak_local_max)

    Returns:
        dict com todas as chaves de run_watershed mais ndvi_mask, ndvi_threshold,
        ndvi_method, pct_veg, gray, gray_threshold, gray_method.
    """
    if ndvi_threshold is None:
        ndvi_threshold, ndvi_method_used = compute_threshold(ndvi_float, ndvi_method, ndvi_fallback)
    else:
        ndvi_method_used = "fixed"
    ndvi_mask = build_ndvi_mask(ndvi_float, ndvi_threshold)
    pct_veg = float(ndvi_mask.mean() * 100)

    gray = rgb2gray(rgb)
    gray_veg = gray[ndvi_mask]
    if gray_veg.size == 0:
        raise ValueError("Máscara NDVI vazia — threshold muito alto")

    gray_threshold, gray_method_used = compute_threshold(gray_veg, gray_method, gray_fallback)
    binary_mask = (gray > gray_threshold) & ndvi_mask

    result = run_watershed(binary_mask, min_distance=min_distance)
    result.update({
        "ndvi_mask":      ndvi_mask,
        "ndvi_threshold": float(ndvi_threshold),
        "ndvi_method":    ndvi_method_used,
        "pct_veg":        pct_veg,
        "gray":           gray,
        "gray_threshold": float(gray_threshold),
        "gray_method":    gray_method_used,
    })
    return result


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZAÇÃO
# ══════════════════════════════════════════════════════════════════════════════

def show_labels(image: np.ndarray, labels: np.ndarray, title: str = "", ax=None) -> None:
    """Exibe os segmentos do watershed via label2rgb. Útil para debug rápido."""
    import matplotlib.pyplot as plt

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    overlay = label2rgb(labels, image=image, bg_label=0)
    ax.imshow(overlay)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    if standalone:
        plt.tight_layout()
        plt.show()


def show_boundaries(image: np.ndarray, labels: np.ndarray, title: str = "", ax=None) -> None:
    """Exibe os contornos dos segmentos sobrepostos à imagem original."""
    import matplotlib.pyplot as plt

    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(image)
    for region_val in np.unique(labels)[1:]:
        boundary = labels == region_val
        ax.contour(boundary, levels=[0.5], colors="red", linewidths=0.5)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    if standalone:
        plt.tight_layout()
        plt.show()
