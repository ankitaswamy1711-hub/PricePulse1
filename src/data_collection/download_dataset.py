"""Dataset collection utility for downloading and verifying UCI Online Retail data."""

import io
import zipfile
import urllib.request
from pathlib import Path
from typing import Optional

import pandas as pd

from src.config import RAW_DATA_DIR, UCI_EXCEL_FILENAME, UCI_ONLINE_RETAIL_URL


def download_uci_online_retail(
    target_dir: Optional[Path] = None,
    force: bool = False,
) -> Path:
    """Download and extract the UCI Online Retail dataset if not already present.

    Dataset: UCI Machine Learning Repository - Online Retail (ID 352)
    License: CC BY 4.0
    """
    out_dir = target_dir or RAW_DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    excel_path = out_dir / UCI_EXCEL_FILENAME

    if excel_path.exists() and not force:
        return excel_path

    req = urllib.request.Request(
        UCI_ONLINE_RETAIL_URL,
        headers={"User-Agent": "PricePulse-DataCollector/1.0"},
    )
    with urllib.request.urlopen(req, timeout=120) as response:
        zip_bytes = response.read()

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        archive.extractall(out_dir)

    if not excel_path.exists():
        raise FileNotFoundError(
            f"Expected {UCI_EXCEL_FILENAME} inside archive, found: {list(out_dir.iterdir())}"
        )
    return excel_path


def load_raw_transactions(excel_path: Optional[Path] = None) -> pd.DataFrame:
    """Load the raw UCI Online Retail Excel dataset into a DataFrame."""
    path = excel_path or download_uci_online_retail()
    df = pd.read_excel(
        path,
        dtype={
            "InvoiceNo": str,
            "StockCode": str,
            "Description": str,
            "Country": str,
        },
    )
    return df


if __name__ == "__main__":
    saved = download_uci_online_retail()
    print(f"Dataset ready at: {saved}")
