"""Run the full analysis and write every result the dashboard needs to artifacts/.

Usage (from the repository root):
    python -m src.pipeline            # full run, about 15-25 minutes
    python -m src.pipeline --no-models  # data + statistics only, about 1 minute
    python -m src.pipeline --prescriptive-only  # decision rules from saved test predictions, about 1 minute
"""
from __future__ import annotations

import argparse
import json
import time

import pandas as pd

from . import analysis as A
from . import modeling as M
from . import prescriptive as P
from .config import ARTIFACTS, PROCESSED_DIR, SONGS_PARQUET
from .data_preprocessing import clean, data_quality_summary, load_raw, median_version_songs


def _csv(obj, name):
    obj.to_csv(ARTIFACTS / f"{name}.csv")


def prescriptive(log=print):
    """Step 4C: decision rules evaluated on the saved artist-grouped test predictions."""
    preds = pd.read_parquet(ARTIFACTS / "test_predictions.parquet")
    r = P.run(preds)
    r["shortlist"].to_csv(ARTIFACTS / "prescriptive_shortlist.csv", index=False)
    r["threshold_sensitivity"].to_csv(ARTIFACTS / "prescriptive_threshold_sensitivity.csv", index=False)
    r["within_genre"].to_csv(ARTIFACTS / "prescriptive_within_genre.csv")
    log("prescriptive artifacts written")


def main(models: bool = True):
    t0 = time.time()
    log = lambda m: print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)
    ARTIFACTS.mkdir(exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    res = clean(raw)
    songs = res.songs
    log(f"cleaned: {len(raw):,} rows -> {len(songs):,} songs")

    # Processed song table for the dashboard (genres stored as '; '-joined text)
    out = songs.drop(columns=["pop_pct_in_genre"]).copy()
    out["genres"] = out["genres"].map("; ".join)
    out.to_parquet(SONGS_PARQUET, index=False)

    metrics = {"data_quality": data_quality_summary(res)}
    metrics["invalid_checks"] = A.invalid_checks(raw)
    metrics["hit_shares"] = A.hit_shares(songs)
    metrics["artists"] = A.artist_concentration(songs)
    metrics["explicit_test"] = A.explicit_test(songs)
    metrics["kruskal"] = A.kruskal_genre(songs, res.df)
    coef, ols_summary = A.ols(songs)
    metrics["ols"] = ols_summary

    _csv(A.describe_raw(raw), "describe_raw")
    _csv(A.describe_songs(songs), "describe_songs")
    _csv(raw["popularity"].value_counts().sort_index().rename("count"), "raw_popularity_counts")
    _csv(A.genre_stats(songs), "genre_stats")
    _csv(A.outlier_shares(songs).rename("share"), "outlier_shares")
    _csv(A.spearman_matrix(songs), "spearman_matrix")
    _csv(A.within_genre(songs), "within_genre_rho")
    _csv(A.spearman_tests(songs).set_index("feature"), "spearman_tests")
    _csv(A.vif_table(songs).rename("VIF"), "vif")
    _csv(coef, "ols_coefficients")
    _csv(A.explicit_groups(songs), "explicit_groups")
    log("analysis artifacts written")

    if models:
        med = median_version_songs(res.trk, res.genre_union)
        r = M.run(songs, med, log=log)
        for k in ["cv_compare", "tuning", "feature_selection", "test", "perm_importance", "ladder",
                  "per_genre", "robust_importance", "sensitivity"]:
            _csv(r[k] if k != "cv_compare" else r[k].set_index("model"), k)
        r["test_predictions"].to_parquet(ARTIFACTS / "test_predictions.parquet", index=False)
        for k in ["split", "leakage_demo", "pred_spread", "robust", "sensitivity_info", "best_params"]:
            metrics[k] = r[k]
        metrics["test"] = r["test"].to_dict(orient="index")
        metrics["ladder"] = r["ladder"].to_dict(orient="index")
        metrics["cv_compare"] = r["cv_compare"].set_index("model").to_dict(orient="index")
        prescriptive(log)

    path = ARTIFACTS / "metrics.json"
    if not models and path.exists():  # keep previously computed model metrics
        old = json.loads(path.read_text())
        old.update(metrics)
        metrics = old
    path.write_text(json.dumps(metrics, indent=2, default=float))
    log("done")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-models", action="store_true", help="skip model training (statistics only)")
    ap.add_argument("--prescriptive-only", action="store_true", help="only recompute decision rules")
    a = ap.parse_args()
    if a.prescriptive_only:
        prescriptive()
    else:
        main(models=not a.no_models)
