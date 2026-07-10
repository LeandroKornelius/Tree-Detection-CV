"""
functions.py — Funções do pipeline SLIC para detecção de copas no Cerrado
TCC 1: Detecção de Espécies Invasoras | UnB/CIC

Conteúdo:
    - I/O: load_rgb, load_ndvi, load_ndre, normalize_band
    - Máscara: compute_otsu_mask, apply_mask_rgb
    - Segmentação: run_slic, apply_protocol, to_hsv, build_slic_input
    - Merge: run_merge, new_merge, hierarchical_merge,
             solidity_merge, maxcov_merge, run_merge_strategy
    - Visualização: show
"""

import time
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from PIL import Image

import rasterio
from skimage.segmentation import slic, mark_boundaries
from skimage.measure import regionprops
from skimage import graph as skgraph
from skimage.color import rgb2lab, rgb2hsv
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_objects, closing, disk


# ══════════════════════════════════════════════════════════════════════════════
# I/O
# ══════════════════════════════════════════════════════════════════════════════

def normalize_band(band: np.ndarray) -> np.ndarray:
    """Normaliza uma banda para [0, 1] usando percentis 2–98."""
    vmin = np.nanpercentile(band, 2)
    vmax = np.nanpercentile(band, 98)
    return np.clip((band - vmin) / (vmax - vmin + 1e-8), 0, 1).astype(np.float32)


def load_rgb(path: Path) -> np.ndarray:
    """Carrega imagem RGB (JPG ou TIF) e normaliza para [0, 1]."""
    ext = path.suffix.lower()
    if ext in [".jpg", ".jpeg"]:
        arr = np.array(Image.open(path).convert("RGB")).astype(np.float32) / 255.0
    else:
        with rasterio.open(path) as src:
            arr = src.read()[:3].astype(np.float32)
        arr = np.moveaxis(arr, 0, -1)
    for c in range(3):
        arr[:, :, c] = normalize_band(arr[:, :, c])
    return arr


def load_ndvi(path: Path) -> np.ndarray:
    """Carrega banda NDVI e normaliza para [0, 1]."""
    with rasterio.open(path) as src:
        band = src.read(1).astype(np.float32)
    return normalize_band(band)


def load_ndre(path: Path) -> np.ndarray:
    """Carrega banda NDRE e normaliza para [0, 1]."""
    with rasterio.open(path) as src:
        band = src.read(1).astype(np.float32)
    return normalize_band(band)


# ══════════════════════════════════════════════════════════════════════════════
# MÁSCARA
# ══════════════════════════════════════════════════════════════════════════════

def compute_otsu_mask(ndvi: np.ndarray,
                      ndvi_otsu_min: float = 0.20,
                      ndvi_otsu_max: float = 0.60) -> tuple:
    """
    Calcula a máscara NDVI via limiarização automática de Otsu.

    Args:
        ndvi          : mapa NDVI normalizado [0, 1]
        ndvi_otsu_min : limite inferior do clipping do limiar
        ndvi_otsu_max : limite superior do clipping do limiar

    Returns:
        mask      : máscara booleana (True = vegetação)
        thresh    : limiar aplicado (após clipping)
        thresh_raw: limiar bruto do Otsu
    """
    thresh_raw = threshold_otsu(ndvi)
    thresh     = float(np.clip(thresh_raw, ndvi_otsu_min, ndvi_otsu_max))
    mask_bruta = (ndvi >= thresh).astype(bool)
    mask_clean = remove_small_objects(mask_bruta, max_size=500)
    return mask_clean.astype(bool), thresh, thresh_raw


def apply_mask_rgb(img_rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zera pixels de não-vegetação na imagem RGB."""
    out = img_rgb.copy()
    out[~mask] = 0.0
    return out


# ══════════════════════════════════════════════════════════════════════════════
# SEGMENTAÇÃO
# ══════════════════════════════════════════════════════════════════════════════

def to_hsv(img_rgb: np.ndarray) -> np.ndarray:
    """Converte RGB para HSV."""
    return rgb2hsv(img_rgb).astype(np.float32)


def run_slic(img: np.ndarray,
             mask: np.ndarray = None,
             n: int = 300,
             comp: float = 10.0,
             sig: float = 0.5) -> tuple:
    """
    Executa o algoritmo SLIC sobre a imagem de entrada.

    Args:
        img  : imagem de entrada (RGB mascarado, HSV, NDVI, etc.)
        mask : máscara booleana de vegetação (opcional)
        n    : número-alvo de superpixels
        comp : compactness — equilíbrio entre cor e espaço
        sig  : sigma — suavização gaussiana antes da segmentação

    Returns:
        segs    : mapa de segmentos (int)
        tempo_s : tempo de execução em segundos
    """
    t0   = time.perf_counter()
    segs = slic(img, n_segments=n, compactness=comp, sigma=sig,
                mask=mask, start_label=1, channel_axis=-1)
    return segs, round(time.perf_counter() - t0, 4)


def apply_protocol(segments: np.ndarray,
                   area_min: int,
                   area_max: int) -> tuple:
    """
    Filtra segmentos por área (protocolo morfológico).

    Args:
        segments : mapa de segmentos
        area_min : área mínima em pixels²
        area_max : área máxima em pixels²

    Returns:
        valid : lista de RegionProps dos segmentos válidos
        vmask : máscara booleana dos segmentos válidos
    """
    props = regionprops(segments)
    valid = [p for p in props if area_min <= p.area <= area_max]
    vmask = np.zeros(segments.shape, dtype=bool)
    for p in valid:
        vmask[segments == p.label] = True
    return valid, vmask


def build_slic_input(img_masked: np.ndarray,
                     ndre_path: Path,
                     mask: np.ndarray,
                     slic_input: str = "RGB") -> np.ndarray:
    """
    Monta a entrada do SLIC conforme a estratégia escolhida.

    Args:
        img_masked : RGB mascarado
        ndre_path  : caminho para o arquivo NDRE
        mask       : máscara de vegetação
        slic_input : 'RGB' | 'NDRE' | 'NDVI'

    Returns:
        Array de entrada para run_slic
    """
    if slic_input == "NDRE":
        if ndre_path is None or not Path(ndre_path).exists():
            print("⚠️  NDRE não disponível — usando RGB como fallback")
            return img_masked
        ndre = load_ndre(ndre_path)
        ndre_masked = ndre.copy()
        ndre_masked[~mask] = 0.0
        return np.stack([ndre_masked, ndre_masked, ndre_masked], axis=-1)
    return img_masked  # default: RGB


# ══════════════════════════════════════════════════════════════════════════════
# MERGE — todas as estratégias testadas
# ══════════════════════════════════════════════════════════════════════════════

def rag_merge(img_rgb: np.ndarray,
              segments: np.ndarray,
              thresh: float = 10.0) -> tuple:
    """
    RAG Merge padrão (scikit-image).
    Critério único: diferença de cor média em LAB.

    Resultado no Cerrado: destrói 75–88% dos candidatos válidos.
    Descartado após Exp B.
    """
    img_lab = rgb2lab(img_rgb)
    rag     = skgraph.rag_mean_color(img_lab, segments, mode="distance")
    segs_out = skgraph.cut_threshold(segments, rag, thresh=thresh)
    n_merges = len(np.unique(segments)) - len(np.unique(segs_out))
    return segs_out, n_merges


def new_merge(img_rgb: np.ndarray,
              segs: np.ndarray,
              color_thresh: float = 8.0,
              std_thresh: float = 8.0,
              area_max: int = 80_000,
              colorspace: str = "LAB",
              mode: str = "single_pass") -> tuple:
    """
    Novo Merge: critérios múltiplos — cor média + desvio padrão + área.
    Calibrado no Exp I (288 combinações).

    Resultado no Cerrado: zero fusões com std=8 — segmentos têm
    desvio padrão interno alto demais. Descartado.
    """
    if colorspace == "LAB":
        img_work = rgb2lab(img_rgb)
    elif colorspace == "HSV":
        img_work = rgb2hsv(img_rgb)
    else:
        img_work = img_rgb.copy()

    segs_out     = segs.copy()
    total_merges = 0

    def compute_all_stats(seg_map, img):
        stats = {}
        for lbl in np.unique(seg_map):
            if lbl == 0:
                continue
            px = img[seg_map == lbl]
            if len(px) == 0:
                continue
            stats[lbl] = (px.mean(axis=0), float(px.std(axis=0).mean()), len(px))
        return stats

    stats = compute_all_stats(segs_out, img_work)

    def can_merge(lA, lB):
        if lA not in stats or lB not in stats:
            return False
        mA, sA, aA = stats[lA]
        mB, sB, aB = stats[lB]
        if aA + aB > area_max:
            return False
        if np.linalg.norm(mA - mB) > color_thresh:
            return False
        n          = aA + aB
        mean_joint = (mA * aA + mB * aB) / n
        var_A      = sA**2 + float(np.sum((mA - mean_joint)**2))
        var_B      = sB**2 + float(np.sum((mB - mean_joint)**2))
        std_joint  = float(np.sqrt(max((aA * var_A + aB * var_B) / n, 0)))
        return std_joint < std_thresh

    def do_merge(lA, lB):
        mA, sA, aA = stats[lA]
        mB, sB, aB = stats[lB]
        n          = aA + aB
        mean_new   = (mA * aA + mB * aB) / n
        var_A      = sA**2 + float(np.sum((mA - mean_new)**2))
        var_B      = sB**2 + float(np.sum((mB - mean_new)**2))
        std_new    = float(np.sqrt(max((aA * var_A + aB * var_B) / n, 0)))
        stats[lA]  = (mean_new, std_new, n)
        del stats[lB]
        segs_out[segs_out == lB] = lA

    max_iter = 50 if mode == "iterative" else 1
    for _ in range(max_iter):
        merges_this_iter = 0
        rag   = skgraph.RAG(segs_out)
        pairs = list(rag.edges())
        for lA, lB in pairs:
            if lA == 0 or lB == 0:
                continue
            if lA not in stats or lB not in stats:
                continue
            if can_merge(lA, lB):
                do_merge(lA, lB)
                merges_this_iter += 1
        total_merges += merges_this_iter
        if mode == "single_pass" or merges_this_iter == 0:
            break

    return segs_out, total_merges


def hierarchical_merge(img_rgb: np.ndarray,
                       segs: np.ndarray,
                       color_thresh: float = 8.0,
                       std_thresh: float = 8.0,
                       area_max: int = 80_000,
                       colorspace: str = "LAB") -> tuple:
    """
    Merge hierárquico usando skimage.graph.merge_hierarchical.
    Funde pares em ordem crescente de distância de cor.
    Testado no Exp M. Descartado.
    """
    img_work = rgb2lab(img_rgb) if colorspace == "LAB" else img_rgb.copy()
    rag      = skgraph.rag_mean_color(img_work, segs, mode="distance")

    label_stats = {}
    for lbl in np.unique(segs):
        if lbl == 0:
            continue
        px = img_work[segs == lbl]
        if len(px) == 0:
            continue
        label_stats[lbl] = {
            "mean": px.mean(axis=0),
            "std" : float(px.std(axis=0).mean()),
            "area": len(px),
        }

    merge_count = [0]

    def _weight_func(graph, src, dst, n):
        sA = graph.nodes[src]
        sN = graph.nodes[n]
        mA = np.array(sA.get("mean color", sA.get("mean", [0, 0, 0])))
        mN = np.array(sN.get("mean color", sN.get("mean", [0, 0, 0])))
        return {"weight": float(np.linalg.norm(mA - mN))}

    def _merge_func(graph, src, dst):
        sA = label_stats.get(src, {})
        sB = label_stats.get(dst, {})
        if not sA or not sB:
            return
        nA, nB   = sA["area"], sB["area"]
        n        = nA + nB
        if n > area_max:
            return
        mean_new = (sA["mean"] * nA + sB["mean"] * nB) / n
        var      = (nA * (sA["std"]**2 + np.sum((sA["mean"] - mean_new)**2)) +
                    nB * (sB["std"]**2 + np.sum((sB["mean"] - mean_new)**2))) / n
        std_new  = float(np.sqrt(max(var, 0)))
        if std_new > std_thresh:
            return
        label_stats[src] = {"mean": mean_new, "std": std_new, "area": n}
        if dst in label_stats:
            del label_stats[dst]
        merge_count[0] += 1

    segs_out = skgraph.merge_hierarchical(
        segs, rag, thresh=color_thresh,
        rag_copy=False, in_place_merge=True,
        merge_func=_merge_func, weight_func=_weight_func
    )
    return segs_out, merge_count[0]


def solidity_merge(segs: np.ndarray,
                   solidity_thresh: float = 0.6,
                   area_max: int = 150_000) -> tuple:
    """
    Merge por solidez: funde segmentos vizinhos se o resultado
    for convexo (solidez >= thresh). Não depende de cor.
    Testado no Exp N.

    Solidez = área / convex_hull_área
    """
    from skimage.morphology import convex_hull_image

    segs_out = segs.copy()
    n_merges = 0
    rag      = skgraph.RAG(segs_out)
    pairs    = [(a, b) for a, b in rag.edges() if a > 0 and b > 0]

    for lA, lB in pairs:
        mask_union = (segs_out == lA) | (segs_out == lB)
        area_union = mask_union.sum()
        if area_union > area_max:
            continue
        try:
            hull  = convex_hull_image(mask_union)
            solid = area_union / hull.sum()
        except Exception:
            continue
        if solid >= solidity_thresh:
            segs_out[segs_out == lB] = lA
            n_merges += 1

    return segs_out, n_merges


def maxcov_merge(segments: np.ndarray,
                 img_lab: np.ndarray,
                 redundancy_thresh: float = 5.0,
                 area_max: int = 80_000) -> tuple:
    """
    MaxCov Merge (Yang et al., 2024).
    Remove regiões redundantes fundindo superpixels com baixa
    variância local em relação aos vizinhos.
    Em standby — planejado para TCC 2 com NDRE.
    """
    segs  = segments.copy()
    stats = {}
    for lbl in np.unique(segs):
        if lbl == 0:
            continue
        px = img_lab[segs == lbl]
        if len(px) == 0:
            continue
        stats[lbl] = {"mean": px.mean(axis=0), "area": len(px)}

    rag = skgraph.RAG(segs)

    local_var = {}
    for lbl in stats:
        neighbors = [n for n in rag.neighbors(lbl) if n > 0 and n in stats]
        if not neighbors:
            local_var[lbl] = 999.0
            continue
        dists = [np.linalg.norm(stats[lbl]["mean"] - stats[n]["mean"])
                 for n in neighbors]
        local_var[lbl] = float(np.mean(dists))

    merged = 0
    for lbl in sorted(local_var, key=local_var.get):
        if local_var[lbl] >= redundancy_thresh:
            break
        if lbl not in stats:
            continue
        neighbors = [n for n in rag.neighbors(lbl) if n > 0 and n in stats]
        if not neighbors:
            continue
        best = min(neighbors,
                   key=lambda n: np.linalg.norm(stats[lbl]["mean"] - stats[n]["mean"]))
        if stats[lbl]["area"] + stats[best]["area"] > area_max:
            continue
        segs[segs == lbl] = best
        stats[best]["area"] += stats[lbl]["area"]
        del stats[lbl]
        merged += 1

    return segs, merged


def run_merge_strategy(strategy: str,
                       img_rgb: np.ndarray,
                       segs: np.ndarray,
                       **kwargs) -> tuple:
    """
    Despachante de estratégias de merge.
    Troque MERGE_STRATEGY na configuração para testar cada uma.

    Estratégias disponíveis:
        'none'         — sem merge (retorna SLIC bruto)
        'rag'          — RAG Merge padrão (Exp B — descartado)
        'new_merge'    — Novo Merge cor+std+área (Exp I — descartado)
        'hierarchical' — Merge hierárquico (Exp M — descartado)
        'solidity'     — Merge por solidez (Exp N)
        'maxcov'       — MaxCov Yang 2024 (Exp Q — standby)

    Args:
        strategy : nome da estratégia
        img_rgb  : imagem RGB original (float [0,1])
        segs     : mapa de segmentos do SLIC
        **kwargs : parâmetros específicos de cada estratégia

    Returns:
        segs_out : mapa de segmentos após merge
        n_merges : número de fusões realizadas
    """
    if strategy == "none":
        return segs, 0
    elif strategy == "rag":
        return rag_merge(img_rgb, segs, **kwargs)
    elif strategy == "new_merge":
        return new_merge(img_rgb, segs, **kwargs)
    elif strategy == "hierarchical":
        return hierarchical_merge(img_rgb, segs, **kwargs)
    elif strategy == "solidity":
        return solidity_merge(segs, **kwargs)
    elif strategy == "maxcov":
        img_lab = rgb2lab(img_rgb)
        return maxcov_merge(segs, img_lab, **kwargs)
    else:
        raise ValueError(f"Estratégia desconhecida: '{strategy}'. "
                         f"Use: none | rag | new_merge | hierarchical | solidity | maxcov")


# ══════════════════════════════════════════════════════════════════════════════
# VISUALIZAÇÃO
# ══════════════════════════════════════════════════════════════════════════════

def show(img: np.ndarray,
         title: str = "",
         cmap=None,
         ax=None) -> None:
    """Exibe uma imagem com título. Útil para debug rápido."""
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(1, 1, figsize=(6, 6))
    ax.imshow(img, cmap=cmap)
    ax.set_title(title, fontsize=10)
    ax.axis("off")
    if standalone:
        plt.tight_layout()
        plt.show()