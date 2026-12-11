"""Ingestion: download the raw Spotify Tracks Dataset into data/raw/dataset.csv.

The CSV is already included in the repository, so this is only needed to re-create it.
Source: https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset (licence: BSD)
Mirror: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset

Usage (from the repository root):
    python scripts/download_data.py           # skips if the file already exists
    python scripts/download_data.py --force   # overwrite
"""
import argparse
import sys
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv"
OUT = Path(__file__).resolve().parents[1] / "data" / "raw" / "dataset.csv"
EXPECTED_ROWS = 114_000


def main(force: bool = False) -> None:
    if OUT.exists() and not force:
        print(f"{OUT} already exists. Use --force to download again.")
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {URL} ...")
    urllib.request.urlretrieve(URL, OUT)
    n = sum(1 for _ in OUT.open(encoding="utf-8")) - 1
    if n != EXPECTED_ROWS:
        sys.exit(f"Warning: expected {EXPECTED_ROWS:,} rows, got {n:,}. The source may have changed.")
    print(f"Saved {OUT} ({n:,} rows).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    main(ap.parse_args().force)
