"""Load the raw Spotify Tracks CSV and build the song-level table.

Mirrors Phase 3 of the notebook exactly (same order of operations, same seed), so the
modeling results reproduce the notebook's numbers.

Steps
1. Drop the index column, the one broken row (no title/artist) and 450 exact duplicate rows.
2. Compute `pop_pct_in_genre` (popularity percentile inside each genre list). Used ONLY as an
   alternative target in the robustness check, never as a feature.
3. One row per track_id (max popularity, all genres kept).
4. One row per SONG (lower-cased title + artist): keep the most-played version, union of genres.
5. Impossible values -> NaN (tempo 0, time_signature 0/1); duration in minutes; explicit as 0/1.
6. Shuffle rows (removes the popularity sort order left by step 4).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import RAW_CSV, RNG

AUDIO_COLS = ["danceability", "energy", "loudness", "speechiness", "acousticness", "instrumentalness",
              "liveness", "valence", "tempo", "duration_ms", "explicit", "key", "mode", "time_signature"]


@dataclass
class CleanResult:
    raw: pd.DataFrame          # original 114,000 rows
    df: pd.DataFrame           # raw minus broken row and exact duplicates (one row per track x genre list)
    trk: pd.DataFrame          # one row per track_id
    songs: pd.DataFrame        # one row per song (unit of analysis)
    genre_union: pd.Series     # song_key -> list of genres across all versions


def load_raw(path=RAW_CSV) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See data/README.md for how to obtain the dataset.")
    return pd.read_csv(path)


def song_key(track_name: pd.Series, artists: pd.Series) -> pd.Series:
    return track_name.str.lower().str.strip() + " || " + artists.str.lower().str.strip()


def finish_song_table(t: pd.DataFrame, genre_union: pd.Series) -> pd.DataFrame:
    """Shared final steps for a one-row-per-song table (used for the main and the sensitivity version)."""
    t = t.copy()
    t["genres"] = t["song_key"].map(genre_union)
    t.loc[t["tempo"] == 0, "tempo"] = np.nan
    t.loc[t["time_signature"].isin([0, 1]), "time_signature"] = np.nan
    t["duration_min"] = t["duration_ms"] / 60000
    t["explicit"] = t["explicit"].astype(int)
    t["main_artist"] = t["artists"].str.split(";").str[0].str.strip()
    return t


def clean(raw: pd.DataFrame) -> CleanResult:
    df = raw.drop(columns="Unnamed: 0").dropna(subset=["track_name", "artists"]).drop_duplicates()
    df["pop_pct_in_genre"] = df.groupby("track_genre")["popularity"].rank(pct=True)

    trk = (df.groupby("track_id")
             .agg(track_name=("track_name", "first"), artists=("artists", "first"),
                  album_name=("album_name", "first"), popularity=("popularity", "max"),
                  pop_pct_in_genre=("pop_pct_in_genre", "mean"),
                  genres=("track_genre", lambda s: sorted(set(s))),
                  **{c: (c, "first") for c in AUDIO_COLS})
             .reset_index())
    trk["song_key"] = song_key(trk["track_name"], trk["artists"])
    trk["n_versions"] = trk.groupby("song_key")["track_id"].transform("count")
    genre_union = trk.groupby("song_key")["genres"].apply(lambda s: sorted(set(g for lst in s for g in lst)))

    songs = trk.sort_values("popularity", ascending=False).drop_duplicates("song_key").copy()
    songs = finish_song_table(songs, genre_union)
    songs = songs.drop(columns="duration_ms").sample(frac=1, random_state=RNG).reset_index(drop=True)
    return CleanResult(raw=raw, df=df, trk=trk, songs=songs, genre_union=genre_union)


def median_version_songs(trk: pd.DataFrame, genre_union: pd.Series) -> pd.DataFrame:
    """Sensitivity check: keep the median-popularity version of each song (lower middle if even)."""
    t = trk.copy()
    t["r"] = t.groupby("song_key")["popularity"].rank(method="first")
    t["nv"] = t.groupby("song_key")["track_id"].transform("count")
    med = t[t["r"] == np.ceil(t["nv"] / 2)].copy()
    med = finish_song_table(med, genre_union)
    return med.sample(frac=1, random_state=RNG).reset_index(drop=True)


def data_quality_summary(res: CleanResult) -> dict:
    raw = res.raw
    tmp = raw.dropna(subset=["track_name", "artists"]).drop_duplicates("track_id").copy()
    tmp["song_key"] = song_key(tmp["track_name"], tmp["artists"])
    n_versions = tmp.groupby("song_key")["track_id"].transform("count")
    gpi = raw.groupby("track_id")["track_genre"].nunique()
    naive = raw.drop_duplicates("track_id")["track_genre"].value_counts()
    return {
        "raw_rows": int(len(raw)),
        "raw_cols": int(raw.shape[1]),
        "missing_rows": int(raw["track_name"].isna().sum()),
        "exact_duplicate_rows": int(raw.drop(columns="Unnamed: 0").duplicated().sum()),
        "repeated_track_id_rows": int(raw["track_id"].duplicated().sum()),
        "unique_track_ids": int(raw["track_id"].nunique()),
        "track_ids_multi_genre": int((gpi > 1).sum()),
        "max_genres_one_track": int(gpi.max()),
        "track_ids_pop_differs": int((raw.groupby("track_id")["popularity"].nunique() > 1).sum()),
        "naive_dedup_acoustic": int(naive.get("acoustic", 0)),
        "naive_dedup_reggaeton": int(naive.get("reggaeton", 0)),
        "track_level_rows": int(len(res.trk)),
        "song_level_rows": int(len(res.songs)),
        "extra_versions": int(len(tmp) - tmp["song_key"].nunique()),
        "zero_share_multi_version": float((tmp.loc[n_versions > 1, "popularity"] == 0).mean()),
        "zero_share_single_version": float((tmp.loc[n_versions == 1, "popularity"] == 0).mean()),
        "zero_share_raw": float((raw["popularity"] == 0).mean()),
        "zero_share_songs": float((res.songs["popularity"] == 0).mean()),
        "median_pop_raw": float(raw["popularity"].median()),
        "median_pop_songs": float(res.songs["popularity"].median()),
        "tempo_zero_rows": int((raw["tempo"] == 0).sum()),
        "time_sig_invalid_rows": int(raw["time_signature"].isin([0, 1]).sum()),
        "tempo_missing_songs": int(res.songs["tempo"].isna().sum()),
        "time_sig_missing_songs": int(res.songs["time_signature"].isna().sum()),
        "genre_labels": int(raw["track_genre"].nunique()),
        "rows_per_genre": int(raw["track_genre"].value_counts().max()),
        "multi_version_songs": int((res.trk.groupby("song_key")["track_id"].count() > 1).sum()),
    }
