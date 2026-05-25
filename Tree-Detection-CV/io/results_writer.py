import pandas as pd
from pathlib import Path

# Official schema — columns must be IDENTICAL in both results CSVs so that
# pd.concat([df_slic, df_watershed]) works without alignment errors.
RESULT_COLUMNS = [
    "image",               # filename (e.g. processed-DJI_20250127_0131_D.JPG)
    "scene_type",          # closed-forest | open-forest | forest-and-street
    "algorithm",           # slic | watershed
    "config",              # p1_conservador | p2_padrao | p3_liberal | p4_restrito
    "area_min",            # px²
    "area_max",            # px²
    # Algorithm-specific parameters (filled per algorithm, blank otherwise)
    "n_segments",          # SLIC: requested number of superpixels
    "compactness",         # SLIC: spatial regularity weight
    "gaussian_sigma",      # Watershed: blur_ksize used
    "min_distance",        # Watershed: dt_threshold used
    "gradient_mode",       # Watershed: thresh_method used
    # Outputs
    "n_crowns",            # crowns detected after area filter
    "tempo_s",             # wall-clock runtime in seconds
    "area_mean",           # px²
    "area_std",            # px²
    "area_cv",             # dimensionless fragmentation indicator
    "eccentricity_mean",   # 0=circle, 1=line
    "obs",                 # manual visual inspection notes (OK/OVER/UNDER/FP-SOLO/FP-RUA/MISTO)
]


def append_result(record: dict, output_path: str | Path) -> None:
    """
    Appends one result row to the CSV file, creating it with a header if it does not exist.

    Writing incrementally (append mode) means a notebook crash mid-run does not
    lose previously computed rows. To start fresh, delete the CSV before running.

    Parameters
    ----------
    record : dict
        Keys matching RESULT_COLUMNS. Missing keys are written as empty strings.

    output_path : str | Path
        Destination CSV path. Parent directories are created if missing.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    row = {col: record.get(col, "") for col in RESULT_COLUMNS}
    df = pd.DataFrame([row])

    write_header = not output_path.exists()
    df.to_csv(output_path, mode="a", header=write_header, index=False)
