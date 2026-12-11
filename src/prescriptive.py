"""Step 4C: prescriptive analytics. Decision rules for shortlisting songs, derived from model predictions.

Decision: an A&R / release-planning team can promote only a fraction (k) of candidate songs.
Which songs should go on the shortlist, and what hit rate can it expect?

Inputs: the artist-grouped TEST set (17,023 songs by artists the models never saw) with
  - actual popularity,
  - `pred_audio`        (Random Forest, 14 audio features),
  - `pred_audio_genre`  (Random Forest, audio + Spotify genre lists).

A "hit" is popularity >= 60 (about the top 11% of songs). The rules are evaluated on songs
the models never trained on, so the numbers estimate how the rule would perform on new artists.

This is a ranking/selection analysis. It does NOT claim that changing a song's audio would
change its popularity (the models capture associations, not causes).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import RNG

HIT = 60
CAPACITIES = [0.05, 0.10, 0.20]
STRATEGIES = {"Audio-only score": "pred_audio", "Genre-informed score": "pred_audio_genre"}
N_BOOT = 1000


def _prep(preds: pd.DataFrame) -> pd.DataFrame:
    t = preds.copy()
    t["main_artist"] = t["artists"].str.split(";").str[0].str.strip()
    t["hit"] = (t["actual"] >= HIT).astype(int)
    return t.reset_index(drop=True)


def _select(scores: np.ndarray, k: float) -> np.ndarray:
    n = max(1, int(len(scores) * k))
    return np.argsort(-scores, kind="stable")[:n]


def _cluster_boot(t: pd.DataFrame, fn, n_boot=N_BOOT, seed=RNG):
    """Resample ARTISTS (all their songs together) and recompute fn on the resampled pool."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(t["main_artist"])
    order = np.argsort(codes, kind="stable")
    starts = np.searchsorted(codes[order], np.arange(len(uniq)))
    ends = np.append(starts[1:], len(order))
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([order[starts[i]:ends[i]] for i in pick])
        out.append(fn(t.iloc[idx]))
    return np.array(out)


def shortlist_table(preds: pd.DataFrame) -> pd.DataFrame:
    """Hit rate, lift, recall and mean popularity for each strategy and shortlist size."""
    t = _prep(preds)
    base = t["hit"].mean()
    rows = []
    for k in CAPACITIES:
        rows.append({"capacity": k, "strategy": "Random selection (baseline)", "hit_rate": base, "lift": 1.0,
                     "recall": k, "mean_popularity": t["actual"].mean(),
                     "hits_per_1000_candidates": base * 1000 * k, "lift_ci_low": np.nan, "lift_ci_high": np.nan})
        for name, col in STRATEGIES.items():
            sel = _select(t[col].values, k)
            hr = t["hit"].values[sel].mean()

            def lift_fn(d, col=col, k=k):
                s = _select(d[col].values, k)
                b = d["hit"].mean()
                return d["hit"].values[s].mean() / b if b > 0 else np.nan
            boot = _cluster_boot(t, lift_fn)
            lo, hi = np.nanpercentile(boot, [2.5, 97.5])
            rows.append({"capacity": k, "strategy": name, "hit_rate": hr, "lift": hr / base,
                         "recall": t["hit"].values[sel].sum() / t["hit"].sum(),
                         "mean_popularity": t["actual"].values[sel].mean(),
                         "hits_per_1000_candidates": hr * 1000 * k, "lift_ci_low": lo, "lift_ci_high": hi})
    return pd.DataFrame(rows)


def threshold_sensitivity(preds: pd.DataFrame, k: float = 0.10) -> pd.DataFrame:
    """Does the conclusion depend on where 'hit' is drawn? (k = 10% shortlist)"""
    t = _prep(preds)
    rows = []
    for thr in [50, 60, 70]:
        hit = (t["actual"] >= thr).values
        r = {"hit_threshold": thr, "base_rate": hit.mean()}
        for name, col in STRATEGIES.items():
            sel = _select(t[col].values, k)
            r[f"{name} hit rate"] = hit[sel].mean()
            r[f"{name} lift"] = hit[sel].mean() / hit.mean()
        rows.append(r)
    return pd.DataFrame(rows)


def within_genre_table(preds: pd.DataFrame, k: float = 0.20, min_songs: int = 100, min_hits: int = 10) -> pd.DataFrame:
    """For a label working inside ONE genre: does ranking by the audio-only score beat random picks?"""
    t = _prep(preds)
    ex = t.assign(genre=t["genres"].str.split("; ")).explode("genre")
    rows = []
    for g, sub in ex.groupby("genre"):
        sub = sub.reset_index(drop=True)
        if len(sub) < min_songs or sub["hit"].sum() < min_hits:
            continue
        base = sub["hit"].mean()
        sel = _select(sub["pred_audio"].values, k)
        hr = sub["hit"].values[sel].mean()

        def lift_fn(d):
            b = d["hit"].mean()
            return d["hit"].values[_select(d["pred_audio"].values, k)].mean() / b if b > 0 else np.nan
        boot = _cluster_boot(sub, lift_fn, n_boot=500)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        rows.append({"genre": g, "test_songs": len(sub), "base_hit_rate": base, "top20_hit_rate": hr,
                     "lift": hr / base, "lift_ci_low": lo, "lift_ci_high": hi})
    out = pd.DataFrame(rows).sort_values("lift", ascending=False).set_index("genre")
    out["recommendation"] = np.where(out["lift_ci_low"] > 1, "Use audio ranking as a screen",
                                     "Do not rely on audio ranking")
    return out


def run(preds: pd.DataFrame) -> dict:
    return {"shortlist": shortlist_table(preds), "threshold_sensitivity": threshold_sensitivity(preds),
            "within_genre": within_genre_table(preds)}
