"""Shared settings: paths (relative to the repository root), random seed and feature lists."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "dataset.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
SONGS_PARQUET = PROCESSED_DIR / "songs.parquet"
ARTIFACTS = ROOT / "artifacts"

RNG = 42  # one seed for every random step, so results are reproducible

# Audio / track features used by the audio-only model (same order as the notebook)
FEATURES = [
    "danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness",
    "liveness", "valence", "tempo", "duration_min", "explicit", "key", "mode", "time_signature",
]
# Continuous features used in EDA and statistics
FEAT_NUM = [
    "danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness",
    "liveness", "valence", "tempo", "duration_min",
]
# Features shown in the decile and within-genre charts
SHOW = ["instrumentalness", "danceability", "loudness", "energy", "acousticness", "duration_min"]
# Genre lists that are moods/contexts rather than musical styles
MOOD_LISTS = ["chill", "happy", "party", "romance", "sad", "sleep", "study"]
