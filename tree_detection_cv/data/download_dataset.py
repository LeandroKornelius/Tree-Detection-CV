"""
Downloads the UAV images from Google Drive and extracts them onto data/raw
"""

import zipfile
import gdown
from loguru import logger
from pathlib import Path
import typer
from typing import Annotated, Callable
import requests
from tqdm import tqdm

from ..config import DATASET_GDRIVE_URL, RAW_DATA_DIR, EXTERNAL_DATA_DIR, ZENODO_RECORD, BENCHMARK_FILES

app = typer.Typer()

def _download_http(url: str, output_path: Path) -> None:
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(output_path, "wb") as f, tqdm(
            total=total, unit="B", unit_scale=True, desc=output_path.name
        ) as bar:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
                bar.update(len(chunk))


def _download_gdrive(url: str, output_path: Path) -> None:
    gdown.download(url=url, output=str(output_path), quiet=False)


def ensure_downloaded(
        url: str, output_path: Path, downloader: Callable[[str, Path], None]
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        logger.info(f"{output_path.name} already present, skipping download")
        return output_path

    logger.info(f"Downloading {output_path.name} from {url}")

    temp = output_path.with_suffix(output_path.suffix + ".part")

    try:
        downloader(url, temp)
        temp.replace(output_path)

    except Exception as e:
        temp.unlink(missing_ok=True)
        raise RuntimeError(f"Download of {output_path.name} failed: {e}") from e

    logger.success(f"Downloaded {output_path}")
    return output_path


def ensure_extracted(zip_path: Path, destination: Path) -> Path: 
    marker = destination / f".{zip_path.stem}_extracted"

    if marker.exists():
        logger.info(f"{zip_path.name} already extracted at {destination}, skipping extraction")
        return destination

    destination.mkdir(parents=True, exist_ok=True)
    logger.info(f"Extracting {zip_path.name} to {destination}")
    try:
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(destination)
    except Exception as e:
        raise RuntimeError(f"Extraction of {zip_path.name} failed: {e}") from e

    marker.touch()
    logger.success(f"{zip_path.name} extracted at {destination}")
    return destination


def download_project_dataset(filename: str = "dataset_stratified.zip") -> None:
    zip_path = RAW_DATA_DIR / filename
    ensure_downloaded(DATASET_GDRIVE_URL, zip_path, _download_gdrive)
    ensure_extracted(zip_path, RAW_DATA_DIR)


def download_benchmark_dataset() -> None:
    names = list(BENCHMARK_FILES)
    base = EXTERNAL_DATA_DIR / "neontree"

    for name in names:
        url = f"https://zenodo.org/records/{ZENODO_RECORD}/files/{name}?download=1"
        zip_path = ensure_downloaded(url, base / name, _download_http)
        ensure_extracted(zip_path, base / Path(name).stem)


@app.command()
def main(
    project_dataset_only: Annotated[
        bool,
        typer.Option(
            help="Restrict the download to only the project's dataset and no external ones"
        ),
    ] = True,
) -> None:
    logger.info(f"project_dataset_only={project_dataset_only}")
    download_project_dataset()

    if project_dataset_only:
        logger.info("Skipping external benchmark datasets")
        return

    download_benchmark_dataset()
    

if __name__ == "__main__":
    app()