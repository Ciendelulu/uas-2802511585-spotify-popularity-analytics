"""Checks that artifacts/ (used by the dashboard, report and slides) reproduce the notebook outputs.

Run after `python -m src.pipeline`:
    python -m pytest tests/ -q
Expected values are copied from the executed notebook (notebooks/Spotify_Popularity_Predictive_Analytics.ipynb).
"""
import json
from pathlib import Path

import pandas as pd
import pytest

ART = Path(__file__).resolve().parents[1] / "artifacts"
M = json.loads((ART / "metrics.json").read_text())
TOL = 0.0015  # rounding tolerance for values printed with 3 decimals


def close(a, b, tol=TOL):
    return abs(a - b) <= tol


def test_data_quality():
    dq = M["data_quality"]
    assert dq["raw_rows"] == 114_000
    assert dq["track_level_rows"] == 89_740
    assert dq["song_level_rows"] == 81_206
    assert dq["extra_versions"] == 8_534
    assert dq["track_ids_multi_genre"] == 16_299
    assert dq["exact_duplicate_rows"] == 450
    assert close(dq["zero_share_raw"], 0.141) and close(dq["zero_share_songs"], 0.058)
    assert dq["tempo_missing_songs"] == 145 and dq["time_sig_missing_songs"] == 927


def test_statistics():
    e = M["explicit_test"]
    assert close(e["mean_diff"], 4.53, 0.005)
    assert close(e["rank_biserial"], 0.121)
    assert close(e["ci_cluster"][0], 3.24, 0.005) and close(e["ci_cluster"][1], 5.84, 0.005)
    assert close(e["ci_naive"][0], 4.04, 0.005) and close(e["ci_naive"][1], 5.05, 0.005)
    assert close(M["kruskal"]["song_level"]["epsilon_squared"], 0.363)
    assert close(M["kruskal"]["raw_rows"]["epsilon_squared"], 0.272)
    assert close(M["ols"]["r2"], 0.0648, 0.0001)


@pytest.mark.skipif("test" not in M, reason="model artifacts not generated")
def test_models():
    t = M["test"]
    assert close(t["Random Forest (tuned)"]["R2"], 0.147) and close(t["Random Forest (tuned)"]["MAE"], 14.315, 0.002)
    assert close(t["Linear Regression"]["R2"], 0.049)
    assert close(t["HistGradientBoosting"]["R2"], 0.138)
    assert close(t["Baseline"]["MAE"], 16.180, 0.002)
    lad = M["ladder"]
    assert close(lad["Genre only"]["R2"], 0.399) and close(lad["Audio + genre"]["R2"], 0.419)
    assert close(lad["Audio + genre (no mood/context lists)"]["R2"], 0.385)
    assert close(M["robust"]["r2_within_genre"], 0.027)
    assert close(M["leakage_demo"]["r2_random_split"], 0.176) and close(M["leakage_demo"]["r2_artist_split"], 0.141)
    assert M["split"]["train"] == 64_183 and M["split"]["test"] == 17_023 and M["split"]["shared_artists"] == 0
    cv = M["cv_compare"]
    assert close(cv["Random Forest"]["cv_r2_mean"], 0.148) and close(cv["Gradient Boosting (HistGB)"]["cv_r2_mean"], 0.150)
    sens = pd.read_csv(ART / "sensitivity.csv", index_col=0)
    assert close(sens.loc["Audio only", "r2_median_version"], 0.135)
    assert close(sens.loc["Audio + genre", "r2_median_version"], 0.407)
    imp = pd.read_csv(ART / "perm_importance.csv", index_col=0)
    assert list(imp.index[:2]) == ["acousticness", "instrumentalness"]


def test_prescriptive():
    sl = pd.read_csv(ART / "prescriptive_shortlist.csv").set_index(["capacity", "strategy"])
    gi, ao = sl.loc[(0.10, "Genre-informed score")], sl.loc[(0.10, "Audio-only score")]
    assert close(sl.loc[(0.10, "Random selection (baseline)"), "hit_rate"], 0.109)
    assert close(gi["hit_rate"], 0.401) and close(gi["lift"], 3.689) and close(gi["lift_ci_low"], 3.274)
    assert close(ao["hit_rate"], 0.247) and close(ao["lift"], 2.268) and close(ao["lift_ci_low"], 1.985)
    wg = pd.read_csv(ART / "prescriptive_within_genre.csv", index_col=0)
    assert len(wg) == 61 and int((wg["lift_ci_low"] > 1).sum()) == 10


def test_notebook_has_no_errors_and_matches():
    import nbformat
    nb = nbformat.read(Path(__file__).resolve().parents[1] / "notebook" / "2802511585_analysis.ipynb", 4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert all(c.execution_count for c in code), "notebook not fully executed"
    assert not any(o.output_type == "error" for c in code for o in c.outputs)
    text = "".join(o.get("text", "") + str(o.get("data", {}).get("text/plain", "")) for c in code for o in c.outputs)
    for s in ["R2 with ARTIST split : 0.141", "0.399", "3.689", "audio ranking reliably beats random (CI above 1): 10"]:
        assert s in text, s
