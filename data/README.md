# Data

| Folder | Content | Created by |
|---|---|---|
| `raw/dataset.csv` | Original Spotify Tracks Dataset, unchanged (114,000 rows × 21 columns, 20 MB) | downloaded once |
| `processed/songs.parquet` | Cleaned song-level table (81,206 songs), one row per song | `python -m src.pipeline` |

**Source:** Spotify Tracks Dataset by maharshipandya
- Hugging Face: https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset
- Kaggle mirror: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset

**Licence:** the dataset card's metadata lists the licence as **BSD**. The underlying values were collected from the Spotify Web API, whose terms apply to the original data.

**Re-download:** `python scripts/download_data.py --force` (from the repository root).

**Size:** the raw CSV (20 MB) and processed Parquet (11 MB) are under GitHub's 50 MB warning and 100 MB limit, so the full data is included and no sample is needed.
