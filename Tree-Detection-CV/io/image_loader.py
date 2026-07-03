import numpy as np
import rasterio
from pathlib import Path

# I chose to run with rasterio instead of cv2 because of possibility of using HSI
def load_rgb(image_path: str | Path) -> tuple[np.ndarray, dict]:
    """
    Loads an image from a path and normalizes it to float32 [0, 1], returning a tuple of data and metadata

    Parameters:
    ----------
    image_path : str | Path

    Returns:
    ----------
    tuple[np.ndarray, dict]
    """
    path = Path(image_path)
    with rasterio.open(path) as src:
        # rasterio reads in (bands, H, W) which will be changed to (H, W, bands)
        data = src.read([1, 2, 3]).astype(np.float32) # RGB
        data = np.transpose(data, (1, 2, 0))

        nodata = src.nodata
        meta = {
            "path": str(path),
            "name": path.name,
            "shape": data.shape,
            "crs": str(src.crs),
            "transform": src.transform,
            "nodata": nodata,
        }

    # nodata mask prior to normalizing the image
    if nodata is not None:
        mask = np.all(data == nodata, axis=-1)  # axis=-1: check across all bands (H, W, bands)
        data[mask] = 0

    # Normalize to [0, 1] by the max type of data
    if data.max() > 1:
        data = data / 255

    data = np.clip(data, 0, 1)
    return data, meta