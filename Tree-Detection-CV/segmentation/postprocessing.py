import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from skimage.segmentation import mark_boundaries
from skimage.measure import regionprops


def build_crown_mask(segments: np.ndarray, valid_labels: list[int]) -> np.ndarray:
    """Boolean mask (H, W): True for regions that passed the area filter."""
    return np.isin(segments, valid_labels)


def save_overlay(
        image_rgb: np.ndarray,
        segments: np.ndarray,
        valid_labels: list[int],
        output_path: str | Path,
        color: tuple = (0.0, 1.0, 0.0),
) -> None:
    """
    Saves the RGB image with boundaries drawn around valid segments.

    Parameters
    ----------
    image_rgb : np.ndarray
        Original RGB image (H, W, 3) float [0, 1].

    segments : np.ndarray
        Label array (H, W) from SLIC or watershed.

    valid_labels : list[int]
        Labels that passed the area filter.

    output_path : str | Path
        Destination file. Parent directories are created if missing.
        Naming convention: data/processed/{image_name}/slic_p2_n400_c10.png

    color : tuple, optional
        RGB color for segment boundaries. Default: green (0, 1, 0).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Zero out invalid segments so mark_boundaries only draws valid ones
    mask_segments = segments * np.isin(segments, valid_labels)
    overlay = mark_boundaries(image_rgb, mask_segments, color=color)
    plt.imsave(str(output_path), overlay)


def compute_region_stats(
        segments: np.ndarray,
        valid_labels: list[int],
        image_rgb: np.ndarray,
) -> dict:
    """
    Computes basic statistics for the valid regions.

    Returns
    -------
    dict with area_mean, area_std, area_cv, eccentricity_mean.
    area_cv (coefficient of variation) = std / mean; high values indicate
    over-segmentation, very low values suggest under-segmentation.
    eccentricity_mean close to 0 = circular crowns; close to 1 = elongated regions.
    """
    props_all = {
        p.label: p
        for p in regionprops(segments, intensity_image=image_rgb)
    }

    areas = [props_all[l].area for l in valid_labels if l in props_all]
    eccs = [props_all[l].eccentricity for l in valid_labels if l in props_all]

    if not areas:
        return {"area_mean": 0, "area_std": 0, "area_cv": 0, "eccentricity_mean": 0}

    area_mean = float(np.mean(areas))
    area_std = float(np.std(areas))

    return {
        "area_mean": round(area_mean, 1),
        "area_std": round(area_std, 1),
        "area_cv": round(area_std / area_mean, 3) if area_mean > 0 else 0,
        "eccentricity_mean": round(float(np.mean(eccs)), 3),
    }
