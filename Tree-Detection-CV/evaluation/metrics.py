import numpy as np
from skimage.measure import regionprops


def compute_metrics(
        image_rgb: np.ndarray,
        segments: np.ndarray,
        valid_labels: list[int],
) -> dict:
    """
    Unsupervised segmentation metrics computed only over regions that passed the
    area filter. No ground-truth annotations required.

    Parameters
    ----------
    image_rgb : np.ndarray
        Original RGB image (H, W, 3) float [0, 1].

    segments : np.ndarray
        Label array (H, W) from SLIC (segments) or watershed (labels).

    valid_labels : list[int]
        Labels retained after area filtering.

    Returns
    -------
    dict
        n_crowns          : int   — number of detected crowns
        area_mean         : float — mean crown area in px²
        area_std          : float — std of crown areas
        area_cv           : float — coefficient of variation (std / mean);
                                    high → over-segmentation, low → under-segmentation
        eccentricity_mean : float — mean region eccentricity (0=circle, 1=line);
                                    high values suggest road edges or grass being detected
    """
    if not valid_labels:
        return {
            "n_crowns": 0,
            "area_mean": 0.0,
            "area_std": 0.0,
            "area_cv": 0.0,
            "eccentricity_mean": 0.0,
        }

    props = {
        p.label: p
        for p in regionprops(segments, intensity_image=image_rgb)
        if p.label in valid_labels
    }

    areas = [props[l].area for l in valid_labels if l in props]
    eccs = [props[l].eccentricity for l in valid_labels if l in props]

    area_mean = float(np.mean(areas))
    area_std = float(np.std(areas))

    return {
        "n_crowns": len(valid_labels),
        "area_mean": round(area_mean, 1),
        "area_std": round(area_std, 1),
        "area_cv": round(area_std / area_mean, 3) if area_mean else 0.0,
        "eccentricity_mean": round(float(np.mean(eccs)), 3),
    }
