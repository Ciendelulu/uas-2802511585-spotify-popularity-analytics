"""Cached loaders. The dashboard only READS precomputed results; it never retrains models.

All numbers come from artifacts/ written by `python -m src.pipeline`, which reproduces the
notebook's results (checked by tests/test_parity.py).
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
SONGS = ROOT / "data" / "processed" / "songs.parquet"

SETUP_HINT = ("Results not found. From the repository root run `python -m src.pipeline` "
              "(see README → Installation).")


@st.cache_data(show_spinner=False)
def metrics() -> dict:
    p = ARTIFACTS / "metrics.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text())


@st.cache_data(show_spinner=False)
def table(name: str, index: bool = True) -> pd.DataFrame | None:
    p = ARTIFACTS / f"{name}.csv"
    if not p.exists():
        return None
    return pd.read_csv(p, index_col=0 if index else None)


@st.cache_data(show_spinner="Loading songs…")
def songs() -> pd.DataFrame | None:
    if not SONGS.exists():
        return None
    df = pd.read_parquet(SONGS)
    df["genre_list"] = df["genres"].str.split("; ")
    return df


@st.cache_data(show_spinner=False)
def test_predictions() -> pd.DataFrame | None:
    p = ARTIFACTS / "test_predictions.parquet"
    return pd.read_parquet(p) if p.exists() else None


def has_models() -> bool:
    return "test" in metrics() and "ladder" in metrics()


def require(*objs) -> bool:
    """Show a friendly message instead of crashing when results are missing."""
    if any(o is None or (isinstance(o, dict) and not o) for o in objs):
        st.info(SETUP_HINT)
        return False
    return True
