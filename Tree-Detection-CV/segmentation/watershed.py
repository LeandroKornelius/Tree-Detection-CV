"""
Watershed segmenter for tree crown delineation with RGB drone images.
Implemented with OpenCV present in the environment.yml of the project.

Pipeline:
  1. Gaussian Blur       → reduces foliage texture noise
  2. Binarization        → separates foreground (crown) from background (soil)
  3. Morphological open  → removes small noise and separates touching regions
  4. Distance transform  → estimates crown centers
  5. cv2.watershed       → segments from markers
  6. Area filter         → discards regions outside min/max bounds
"""

import time

import cv2
import numpy as np
from skimage.feature import peak_local_max


# --- internal helpers ---


def _to_gray_uint8(image: np.ndarray) -> np.ndarray:
    """
    Converts input image to uint8 grayscale.
    Accepts: RGB float [0, 1], RGB uint8, or grayscale.
    """
    if image.ndim == 2:
        gray = image
    elif image.shape[2] == 3:
        # RGB → grayscale via luminance weights (better for vegetation than BGR default of cv2)
        gray = (
            0.299 * image[:, :, 0]
            + 0.587 * image[:, :, 1]
            + 0.114 * image[:, :, 2]
        )
    else:
        raise ValueError(f"Unsupported image format: shape={image.shape}")

    if gray.dtype != np.uint8:
        gray = (gray * 255).clip(0, 255).astype(np.uint8)
    return gray


def _binarize(gray: np.ndarray, method: str) -> np.ndarray:
    """
    Applies binarization and returns a uint8 mask with values 0 or 255.

    method='otsu' : global automatic threshold (Otsu 1979).
    """
    if method == "otsu":
        _, binary = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
    else:
        raise ValueError(f"thresh_method must be 'otsu', got '{method}'")
    return binary


def _apply_morphology(binary: np.ndarray, kernel_size: int, iterations: int) -> np.ndarray:
    """
    Morphological opening (erosion → dilation).
    Removes small noise and narrows bridges between adjacent regions.
    kernel_size must be odd and >= 3.
    """
    ksize = max(3, kernel_size | 1)  # enforce odd
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (ksize, ksize)  # ellipse fits circular crown shapes better
    )
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=iterations)
    return opened


def _compute_distance_transform(binary: np.ndarray, distance_type: str) -> np.ndarray:
    """
    Distance transform: each foreground pixel receives the distance to the nearest
    background pixel. The peak of the transform corresponds to the geometric center
    of a crown, which is used to place watershed markers.

    distance_type: 'euclidean' → cv2.DIST_L2 (most precise)
                   'manhattan'  → cv2.DIST_L1 (faster)
                   'chessboard' → cv2.DIST_C  (less precise, rarely needed)
    """
    dist_map = {
        "euclidean": cv2.DIST_L2,
        "manhattan": cv2.DIST_L1,
        "chessboard": cv2.DIST_C,
    }
    if distance_type not in dist_map:
        raise ValueError(
            f"distance_transform must be 'euclidean', 'manhattan', or 'chessboard', "
            f"got '{distance_type}'"
        )
    dist = cv2.distanceTransform(binary, dist_map[distance_type], maskSize=5)
    return dist.astype(np.float32)


def _extract_markers(dist: np.ndarray, min_distance: int) -> tuple[np.ndarray, int]:
    """
    Finds local maxima of the distance transform and labels them as watershed markers.
    Each local maximum = one candidate crown center.

    Uses peak_local_max instead of a global threshold so that small crowns are not
    suppressed when a large crown dominates dist.max() in the scene.

    min_distance : minimum pixel separation between distinct peaks.
    """
    coords = peak_local_max(
        dist,
        min_distance=min_distance,
        threshold_abs=1,      # only peaks inside foreground (dist > 0)
        exclude_border=False,
    )
    local_max = np.zeros(dist.shape, dtype=np.uint8)
    if len(coords) > 0:
        local_max[coords[:, 0], coords[:, 1]] = 255

    # Label connected regions — each region = one potential crown
    n_markers, markers = cv2.connectedComponents(local_max)

    # cv2.watershed reserves 0 for background; shift all labels by +1 so that
    # the real background becomes 1 and crown markers start at 2
    markers = markers + 1

    # Pixels that are neither sure foreground nor sure background get label 0
    # so watershed fills them in
    sure_bg = cv2.dilate(
        (dist > 0).astype(np.uint8) * 255,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=3,
    )
    unknown = cv2.subtract(sure_bg, local_max)
    markers[unknown == 255] = 0

    return markers, n_markers


# --- public function ---


def run_watershed(
        image: np.ndarray,
        *,
        blur_ksize: int = 5,
        thresh_method: str = "otsu",
        morph_kernel: int = 3,
        morph_iterations: int = 2,
        distance_transform: str = "euclidean",
        min_distance: int = 15,
        min_area_px: int = 200,
        max_area_px: int = 15000,
) -> dict:
    """
    Applies watershed segmentation to separate tree crowns in RGB drone images.

    Parameters
    ----------
    image : np.ndarray
        Input image (H, W, 3) as RGB float [0, 1] or uint8.

    blur_ksize : int, optional, default=5
        Gaussian blur kernel size before thresholding. Must be odd (3, 5, or 7).

    thresh_method : str, optional, default="otsu"
        Binarization strategy: 'otsu' (global Otsu threshold).

    morph_kernel : int, optional, default=3
        Structuring element size for morphological opening.

    morph_iterations : int, optional, default=2
        Number of morphological opening iterations. Increase to 3 for dense canopy.

    distance_transform : str, optional, default="euclidean"
        Distance metric for the distance transform step.

    min_distance : int, optional, default=15
        Minimum pixel separation between crown center peaks in the distance transform.
        Lower → more markers → more crowns (risk of over-segmentation).
        Higher → fewer markers → crowns may be merged (under-segmentation).
        At ~5 cm/px: 10 ≈ 0.5 m, 15 ≈ 0.75 m, 20 ≈ 1 m.

    min_area_px : int, optional, default=200
        Minimum crown area in pixels. Corresponds to area_configs p1–p4 in the YAML.

    max_area_px : int, optional, default=15000
        Maximum crown area in pixels.

    Returns
    -------
    dict
        labels                   : np.ndarray int32 (H, W) — pixel label
                                   (1=background, -1=region border, >=2=crown)
        valid_labels             : list[int] — labels that passed the area filter
        n_crowns                 : int — number of detected crowns
        elapsed_s                : float — wall-clock runtime in seconds
        intermediates            : dict — per-stage arrays for visual debugging
        params                   : dict — all parameters used in this call
    """
    t0 = time.perf_counter()

    # --- input validation ---
    if image.ndim not in (2, 3):
        raise ValueError("image must be 2D (grayscale) or 3D (RGB/RGBA).")
    if min_distance < 1:
        raise ValueError("min_distance must be >= 1.")
    if blur_ksize % 2 == 0:
        raise ValueError("blur_ksize must be odd (e.g. 3, 5, 7).")

    # --- stage 1: pre-processing ---
    gray = _to_gray_uint8(image)
    blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), sigmaX=0)
    # sigmaX=0 → cv2 derives sigma automatically from ksize

    # --- stage 2: binarization ---
    binary = _binarize(blurred, thresh_method)

    # --- stage 3: morphological opening ---
    cleaned = _apply_morphology(binary, morph_kernel, morph_iterations)

    # --- stage 4: distance transform + markers ---
    dist = _compute_distance_transform(cleaned, distance_transform)
    markers, n_markers_raw = _extract_markers(dist, min_distance)

    # --- stage 5: watershed ---
    # cv2.watershed requires a 3-channel uint8 image in BGR order
    if image.ndim == 2 or image.shape[2] == 1:
        img_u8 = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    else:
        img_u8 = (image * 255).clip(0, 255).astype(np.uint8) if image.dtype != np.uint8 else image
        img_u8 = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)  # image_loader returns RGB; cv2 uses BGR

    labels = cv2.watershed(img_u8, markers.copy())
    # After cv2.watershed:
    #   -1 : region border
    #    1 : background
    #   >=2 : segmented regions (crown candidates)

    # --- stage 6: area filter ---
    valid_labels = []
    for region_label in range(2, n_markers_raw + 2):
        area = int(np.sum(labels == region_label))
        if min_area_px <= area <= max_area_px:
            valid_labels.append(region_label)

    elapsed = round(time.perf_counter() - t0, 4)

    return {
        "labels": labels,
        "valid_labels": valid_labels,
        "n_crowns": len(valid_labels),
        "elapsed_s": elapsed,
        "intermediates": {
            "gray": gray,
            "blurred": blurred,
            "binary": binary,
            "cleaned": cleaned,
            "dist": dist,
            "markers_before_watershed": markers,
        },
        "params": {
            "blur_ksize": blur_ksize,
            "thresh_method": thresh_method,
            "morph_kernel": morph_kernel,
            "morph_iterations": morph_iterations,
            "distance_transform": distance_transform,
            "min_distance": min_distance,
            "min_area_px": min_area_px,
            "max_area_px": max_area_px,
        },
    }
