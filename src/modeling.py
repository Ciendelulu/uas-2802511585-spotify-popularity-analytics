"""Predictive modeling (notebook Phase 6), reproducing the notebook step by step.

Key design decisions
- Target: `popularity` (0-100), song level, regression.
- Split: 80/20 GroupShuffleSplit by main artist (no artist in both train and test).
- Model selection: 5-fold GroupKFold on the training set only; tuning with 3-fold GroupKFold.
- Imputation inside the Pipeline so medians come from training data only.
- The test set is used once per reported model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

from .config import FEATURES, MOOD_LISTS, RNG


def make(model, scale=False):
    steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("sc", StandardScaler()))
    return Pipeline(steps + [("m", model)])


def scores(y_true, p):
    return {"R2": r2_score(y_true, p), "MAE": mean_absolute_error(y_true, p),
            "RMSE": mean_squared_error(y_true, p) ** .5}


def run(songs: pd.DataFrame, median_songs: pd.DataFrame, log=print) -> dict:
    out = {}
    X, y, groups = songs[FEATURES], songs["popularity"], songs["main_artist"]
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RNG).split(X, y, groups))
    X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
    out["split"] = {"train": int(len(tr)), "test": int(len(te)),
                    "shared_artists": int(len(set(groups.iloc[tr]) & set(groups.iloc[te]))),
                    "mean_pop_train": float(y_tr.mean()), "mean_pop_test": float(y_te.mean())}
    log("split done")

    # Random split vs artist-grouped split (leakage demonstration)
    rf_quick = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("rf", RandomForestRegressor(n_estimators=150, min_samples_leaf=5, n_jobs=-1, random_state=RNG))])
    a, b, c, d_ = train_test_split(X, y, test_size=0.2, random_state=RNG)
    r2_random = r2_score(d_, rf_quick.fit(a, c).predict(b))
    r2_group = r2_score(y_te, rf_quick.fit(X_tr, y_tr).predict(X_te))
    out["leakage_demo"] = {"r2_random_split": float(r2_random), "r2_artist_split": float(r2_group)}
    log("leakage demo done")

    # Model comparison with grouped CV on the training set
    models = {
        "Baseline (predict train mean)": make(DummyRegressor()),
        "Multiple Linear Regression": make(LinearRegression(), scale=True),
        "Random Forest": make(RandomForestRegressor(n_estimators=150, min_samples_leaf=5, n_jobs=-1, random_state=RNG)),
        "Gradient Boosting (HistGB)": make(HistGradientBoostingRegressor(random_state=RNG)),
    }
    cv_rows = []
    for name, m in models.items():
        cv = cross_validate(m, X_tr, y_tr, groups=groups.iloc[tr], cv=GroupKFold(n_splits=5),
                            scoring=["r2", "neg_mean_absolute_error"], n_jobs=1)
        cv_rows.append({"model": name, "cv_r2_mean": cv["test_r2"].mean(), "cv_r2_sd": cv["test_r2"].std(),
                        "cv_mae_mean": -cv["test_neg_mean_absolute_error"].mean()})
    out["cv_compare"] = pd.DataFrame(cv_rows)
    log("cv compare done")

    # Tuning
    tune = []
    for leaf in [5, 20, 50]:
        for mf in [0.33, 0.6]:
            m = make(RandomForestRegressor(n_estimators=150, min_samples_leaf=leaf, max_features=mf, n_jobs=-1, random_state=RNG))
            cv = cross_validate(m, X_tr, y_tr, groups=groups.iloc[tr], cv=GroupKFold(n_splits=3), scoring="r2")
            tune.append({"min_samples_leaf": leaf, "max_features": mf, "cv_r2": cv["test_score"].mean()})
    tune = pd.DataFrame(tune).sort_values("cv_r2", ascending=False)
    best = tune.iloc[0]
    out["tuning"] = tune
    leaf, mf = int(best.min_samples_leaf), float(best.max_features)
    log("tuning done")

    def rf_tuned(n=300):
        return make(RandomForestRegressor(n_estimators=n, min_samples_leaf=leaf, max_features=mf, n_jobs=-1, random_state=RNG))

    # Feature-selection check
    def cv_r2(feats):
        return cross_validate(rf_tuned(150), X_tr[feats], y_tr, groups=groups.iloc[tr],
                              cv=GroupKFold(n_splits=3), scoring="r2")["test_score"].mean()
    sets = {"all 14 features": FEATURES,
            "drop loudness": [f for f in FEATURES if f != "loudness"],
            "drop acousticness": [f for f in FEATURES if f != "acousticness"],
            "drop key, mode, time_signature": [f for f in FEATURES if f not in ["key", "mode", "time_signature"]]}
    out["feature_selection"] = pd.Series({k: cv_r2(v) for k, v in sets.items()}, name="cv_r2").to_frame()
    log("feature selection done")

    # Final test evaluation
    final = rf_tuned().fit(X_tr, y_tr)
    pred = final.predict(X_te)
    base = np.full(len(y_te), y_tr.mean())
    lin = make(LinearRegression(), scale=True).fit(X_tr, y_tr).predict(X_te)
    hgb = make(HistGradientBoostingRegressor(random_state=RNG)).fit(X_tr, y_tr).predict(X_te)
    out["test"] = pd.DataFrame({"Baseline": scores(y_te, base), "Linear Regression": scores(y_te, lin),
                                "Random Forest (tuned)": scores(y_te, pred),
                                "HistGradientBoosting": scores(y_te, hgb)}).T
    out["pred_spread"] = {"actual_sd": float(y_te.std()), "pred_sd": float(pred.std())}
    log("final test done")

    pi = permutation_importance(final, X_te, y_te, n_repeats=5, random_state=RNG, n_jobs=1, scoring="r2")
    imp = pd.Series(pi.importances_mean, index=FEATURES)
    out["perm_importance"] = pd.DataFrame({"mean": imp, "std": pi.importances_std}, index=FEATURES).sort_values("mean", ascending=False)
    log("permutation importance done")

    # Genre ladder
    mlb = MultiLabelBinarizer()
    G = pd.DataFrame(mlb.fit_transform(songs["genres"]), columns=["g_" + g for g in mlb.classes_], index=songs.index)
    XG = pd.concat([X, G], axis=1)
    predG = rf_tuned().fit(XG.iloc[tr], y_tr).predict(XG.iloc[te])
    predGo = rf_tuned().fit(G.iloc[tr], y_tr).predict(G.iloc[te])
    XGnm = XG.drop(columns=["g_" + m for m in MOOD_LISTS])
    predGnm = rf_tuned().fit(XGnm.iloc[tr], y_tr).predict(XGnm.iloc[te])
    out["ladder"] = pd.DataFrame({"Audio only": scores(y_te, pred), "Genre only": scores(y_te, predGo),
                                  "Audio + genre": scores(y_te, predG),
                                  "Audio + genre (no mood/context lists)": scores(y_te, predGnm)}).T
    log("genre ladder done")

    # Per-genre error of the audio-only model
    err = pd.DataFrame({"genres": songs["genres"].iloc[te].values, "abs_err": np.abs(y_te.values - pred),
                        "actual": y_te.values}).explode("genres")
    pg = err.groupby("genres").agg(n=("abs_err", "size"), MAE=("abs_err", "mean"), mean_actual=("actual", "mean"))
    out["per_genre"] = pg[pg.n >= 50].sort_values("MAE")

    # Robustness: within-genre percentile target
    y_pct = songs["pop_pct_in_genre"]
    rfP = rf_tuned().fit(X_tr, y_pct.iloc[tr])
    pP = rfP.predict(X_te)
    piP = permutation_importance(rfP, X_te, y_pct.iloc[te], n_repeats=5, random_state=RNG, scoring="r2")
    out["robust"] = {"r2_within_genre": float(r2_score(y_pct.iloc[te], pP))}
    out["robust_importance"] = pd.DataFrame({"raw_popularity_target": imp,
                                             "within_genre_target": pd.Series(piP.importances_mean, index=FEATURES)}
                                            ).sort_values("raw_popularity_target", ascending=False)
    log("robustness done")

    # Sensitivity: median version
    Xm, ym, gm_ = median_songs[FEATURES], median_songs["popularity"], median_songs["main_artist"]
    trm, tem = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RNG).split(Xm, ym, gm_))
    Gm = pd.DataFrame(mlb.transform(median_songs["genres"]), columns=G.columns)
    rows = {}
    for name, XX in [("Audio only", Xm), ("Genre only", Gm), ("Audio + genre", pd.concat([Xm, Gm], axis=1))]:
        p = rf_tuned().fit(XX.iloc[trm], ym.iloc[trm]).predict(XX.iloc[tem])
        rows[name] = {"r2_median_version": r2_score(ym.iloc[tem], p), "mae_median_version": mean_absolute_error(ym.iloc[tem], p)}
    sens = pd.DataFrame(rows).T
    sens["r2_main"] = out["ladder"].loc[["Audio only", "Genre only", "Audio + genre"], "R2"].values
    out["sensitivity"] = sens
    out["sensitivity_info"] = {"zero_share": float((median_songs.popularity == 0).mean()),
                               "mean_pop": float(median_songs.popularity.mean()),
                               "mean_pop_main": float(songs.popularity.mean())}
    log("sensitivity done")

    out["test_predictions"] = pd.DataFrame({
        "track_name": songs["track_name"].iloc[te].values, "artists": songs["artists"].iloc[te].values,
        "genres": songs["genres"].iloc[te].map("; ".join).values,
        "actual": y_te.values, "pred_audio": pred, "pred_audio_genre": predG})
    out["best_params"] = {"min_samples_leaf": leaf, "max_features": mf}
    return out
