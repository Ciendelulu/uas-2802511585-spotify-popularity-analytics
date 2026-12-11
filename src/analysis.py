"""Descriptive statistics, EDA tables and statistical tests (notebook Phases 1, 3, 4 and 5).

Every function returns plain pandas objects / dicts; `run()` writes them to artifacts/.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

from .config import FEAT_NUM, RNG, SHOW


def describe_raw(raw: pd.DataFrame) -> pd.DataFrame:
    num_cols = ["popularity", "duration_ms", "danceability", "energy", "loudness", "speechiness",
                "acousticness", "instrumentalness", "liveness", "valence", "tempo"]
    desc = raw[num_cols].describe(percentiles=[.05, .25, .5, .75, .95]).T
    desc["median"] = raw[num_cols].median()
    desc["mode"] = raw[num_cols].mode().iloc[0]
    desc["skew"] = raw[num_cols].skew()
    return desc


def describe_songs(songs: pd.DataFrame) -> pd.DataFrame:
    cols = ["popularity"] + FEAT_NUM
    desc = songs[cols].describe(percentiles=[.25, .5, .75]).T
    desc["median"] = songs[cols].median()
    desc["skew"] = songs[cols].skew()
    return desc


def genre_stats(songs: pd.DataFrame) -> pd.DataFrame:
    ex = songs[["popularity", "genres"]].explode("genres")
    return ex.groupby("genres")["popularity"].agg(["mean", "median", "size"]).sort_values("mean")


def outlier_shares(songs: pd.DataFrame) -> pd.Series:
    q1, q3 = songs[FEAT_NUM].quantile(.25), songs[FEAT_NUM].quantile(.75)
    iqr = q3 - q1
    out = ((songs[FEAT_NUM] < q1 - 1.5 * iqr) | (songs[FEAT_NUM] > q3 + 1.5 * iqr)).mean()
    return out.sort_values(ascending=False)


def invalid_checks(raw: pd.DataFrame) -> dict:
    return {
        "duration_ms == 0": int((raw["duration_ms"] == 0).sum()),
        "duration > 10 min": int((raw["duration_ms"] > 600_000).sum()),
        "duration < 1 min": int((raw["duration_ms"] < 60_000).sum()),
        "tempo == 0": int((raw["tempo"] == 0).sum()),
        "time_signature 0 or 1": int(raw["time_signature"].isin([0, 1]).sum()),
        "loudness > 0 dB": int((raw["loudness"] > 0).sum()),
        "speechiness > 0.66": int((raw["speechiness"] > 0.66).sum()),
        "speechiness > 0.66 in comedy": int((raw.loc[raw["speechiness"] > 0.66, "track_genre"] == "comedy").sum()),
    }


def hit_shares(songs: pd.DataFrame) -> dict:
    return {str(t): float((songs["popularity"] >= t).mean()) for t in [50, 60, 70, 80]}


def artist_concentration(songs: pd.DataFrame) -> dict:
    vc = songs["main_artist"].value_counts()
    return {"unique_main_artists": int(len(vc)),
            "top1pct_share": float(vc.head(int(len(vc) * 0.01)).sum() / len(songs)),
            "top_artists": {k: int(v) for k, v in vc.head(5).items()}}


def spearman_matrix(songs: pd.DataFrame) -> pd.DataFrame:
    return songs[["popularity"] + FEAT_NUM + ["explicit"]].corr(method="spearman")


def within_genre(songs: pd.DataFrame, min_n: int = 300) -> pd.DataFrame:
    ex = songs[["popularity"] + SHOW + ["genres"]].explode("genres")
    rows = []
    for g, sub in ex.groupby("genres"):
        if len(sub) >= min_n:
            rows.append({"genre": g, **{c: stats.spearmanr(sub[c], sub["popularity"], nan_policy="omit")[0]
                                        for c in SHOW}})
    return pd.DataFrame(rows).set_index("genre")


def spearman_tests(songs: pd.DataFrame) -> pd.DataFrame:
    res = []
    for c in FEAT_NUM + ["explicit"]:
        s = songs[[c, "popularity"]].dropna()
        rho, p = stats.spearmanr(s[c], s["popularity"])
        res.append({"feature": c, "rho": rho, "p_value": p, "rho_squared_pct": rho ** 2 * 100})
    return pd.DataFrame(res).sort_values("rho")


def explicit_test(songs: pd.DataFrame) -> dict:
    a = songs.loc[songs.explicit == 1, "popularity"]
    b = songs.loc[songs.explicit == 0, "popularity"]
    U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    rng = np.random.default_rng(RNG)
    boot = [rng.choice(a.values, len(a)).mean() - rng.choice(b.values, len(b)).mean() for _ in range(2000)]
    lo_n, hi_n = np.percentile(boot, [2.5, 97.5])
    agg = songs.groupby(["main_artist", "explicit"])["popularity"].agg(["sum", "count"]).unstack(fill_value=0)
    S1, C1 = agg[("sum", 1)].values, agg[("count", 1)].values
    S0, C0 = agg[("sum", 0)].values, agg[("count", 0)].values
    cboot = []
    for _ in range(2000):
        i = rng.integers(0, len(agg), len(agg))
        cboot.append(S1[i].sum() / C1[i].sum() - S0[i].sum() / C0[i].sum())
    lo, hi = np.percentile(cboot, [2.5, 97.5])
    return {"n_explicit": int(len(a)), "n_not_explicit": int(len(b)),
            "median_explicit": float(a.median()), "median_not_explicit": float(b.median()),
            "mean_explicit": float(a.mean()), "mean_not_explicit": float(b.mean()),
            "mean_diff": float(a.mean() - b.mean()), "U": float(U), "p_value": float(p),
            "rank_biserial": float(2 * U / (len(a) * len(b)) - 1),
            "ci_naive": [float(lo_n), float(hi_n)], "ci_cluster": [float(lo), float(hi)]}


def kruskal_genre(songs: pd.DataFrame, df: pd.DataFrame) -> dict:
    ex = songs[["popularity", "genres"]].explode("genres")

    def kw(frame, gcol):
        groups = [g.values for _, g in frame.groupby(gcol)["popularity"]]
        H, p = stats.kruskal(*groups)
        n, k = len(frame), len(groups)
        return {"n": int(n), "H": float(H), "df": int(k - 1), "p_value": float(p),
                "epsilon_squared": float((H - k + 1) / (n - k))}
    return {"song_level": kw(ex, "genres"), "raw_rows": kw(df, "track_genre")}


def vif_table(songs: pd.DataFrame) -> pd.Series:
    Xv = sm.add_constant(songs[FEAT_NUM + ["explicit"]].dropna())
    return pd.Series([variance_inflation_factor(Xv.values, i) for i in range(1, Xv.shape[1])],
                     index=Xv.columns[1:]).sort_values(ascending=False)


def ols(songs: pd.DataFrame):
    Xo = songs[FEAT_NUM + ["explicit", "mode"]].dropna()
    yo = songs.loc[Xo.index, "popularity"]
    Xs = (Xo - Xo.mean()) / Xo.std()
    fit = sm.OLS(yo, sm.add_constant(Xs)).fit(cov_type="HC3")
    coef = pd.DataFrame({"coef_per_1SD": fit.params, "p_value": fit.pvalues}).drop("const").sort_values("coef_per_1SD")
    summary = {"r2": float(fit.rsquared), "adj_r2": float(fit.rsquared_adj), "n": int(fit.nobs),
               "resid_skew": float(stats.skew(fit.resid)), "resid_kurtosis": float(stats.kurtosis(fit.resid))}
    return coef, summary


def explicit_groups(songs: pd.DataFrame) -> pd.DataFrame:
    return songs.groupby("explicit")["popularity"].agg(["count", "mean", "median"])
