import numpy as np
import plotly.graph_objects as go
import streamlit as st

from components import data as D
from components.ui import ACCENT, ACCENT_SOFT, NEUTRAL, NEUTRAL_DARK, WARN, callout, kpi_row, page_header, show

LABELS = {"danceability": "Danceability", "energy": "Energy", "loudness": "Loudness",
          "speechiness": "Speechiness", "acousticness": "Acousticness", "instrumentalness": "Instrumentalness",
          "liveness": "Liveness", "valence": "Valence", "tempo": "Tempo", "duration_min": "Duration",
          "explicit": "Explicit", "key": "Key", "mode": "Mode", "time_signature": "Time signature"}

m = D.metrics()
page_header("Analysis", "Predictive analytics",
            "Predicting popularity (0–100) for songs by artists the model has never seen. All metrics come "
            "from the project notebook's pipeline and are unchanged here.")
if not D.has_models():
    st.info(D.SETUP_HINT)
    st.stop()
cv, test, fs, imp = D.table("cv_compare"), D.table("test"), D.table("feature_selection"), D.table("perm_importance")
lad, pg, preds = D.table("ladder"), D.table("per_genre"), D.test_predictions()
if not D.require(cv, test, fs, imp, lad, pg, preds):
    st.stop()

sp, rf, base = m["split"], m["test"]["Random Forest (tuned)"], m["test"]["Baseline"]
kpi_row([
    ("Best audio-only model", "Random Forest", f"tuned: min_samples_leaf {m['best_params']['min_samples_leaf']}, "
                                               f"max_features {m['best_params']['max_features']}"),
    ("Test R²", f"{rf['R2']:.3f}", f"baseline {base['R2']:.3f}"),
    ("Test MAE", f"{rf['MAE']:.1f} pts", f"baseline {base['MAE']:.1f} pts ({(base['MAE'] - rf['MAE']) / base['MAE']:.1%} lower)"),
    ("Train / test songs", f"{sp['train']:,} / {sp['test']:,}", f"{sp['shared_artists']} artists in both"),
], accent_first=True)

st.header("How the models were built")
st.markdown(f"""
- **Target:** popularity at song level (regression). Hit/non-hit classification was rejected because it throws
  information away and only {m['hit_shares']['60']:.1%} of songs reach 60+.
- **Features:** 14 audio and track features, all known before release. Identifiers, titles and anything derived
  from popularity were excluded.
- **Split:** 80/20, **grouped by main artist**. Model choice used 5-fold grouped cross-validation on the training
  set only. The test set was used once per reported model.
- **Preprocessing:** median imputation for invalid tempo and time signature, fitted inside the pipeline on
  training data only. Scaling for linear regression only.
""")
ld = m["leakage_demo"]
callout(f"<b>Why group by artist?</b> The same model scores R² {ld['r2_random_split']:.3f} with a random split but "
        f"{ld['r2_artist_split']:.3f} when no artist appears in both sets. A random split overstates performance by "
        f"about {ld['r2_random_split'] / ld['r2_artist_split'] - 1:.0%} because the model partly recognises artists. "
        f"A label predicting new releases needs the grouped number.", "note")

st.header("Model comparison")
c1, c2 = st.columns(2)
with c1:
    d = cv.sort_values("cv_r2_mean")
    fig = go.Figure(go.Bar(x=d["cv_r2_mean"], y=d.index, orientation="h",
                           error_x=dict(type="data", array=d["cv_r2_sd"], color=NEUTRAL_DARK),
                           marker_color=[ACCENT if "Random Forest" in i else NEUTRAL for i in d.index],
                           hovertemplate="%{y}: CV R² %{x:.3f}<extra></extra>"))
    fig.update_layout(title="5-fold grouped cross-validation (training set)", xaxis_title="Mean R² (± SD)",
                      yaxis_title="")
    show(fig, 320)
with c2:
    t = test.rename(index={"Random Forest (tuned)": "Random Forest"}).sort_values("R2")
    fig = go.Figure(go.Bar(x=t["R2"], y=t.index, orientation="h",
                           marker_color=[ACCENT if i == "Random Forest" else NEUTRAL for i in t.index],
                           text=[f"MAE {v:.1f}" if r > 0.01 else "" for v, r in zip(t["MAE"], t["R2"])], textposition="outside", cliponaxis=False,
                           hovertemplate="%{y}: test R² %{x:.3f}<extra></extra>"))
    fig.update_layout(title="Final test set (unseen artists)", xaxis=dict(title="R²", range=[-0.02, 0.2]),
                      yaxis_title="")
    show(fig, 320)
st.dataframe(test.round(3).rename(columns={"R2": "R²", "MAE": "MAE (points)", "RMSE": "RMSE (points)"}),
             width="stretch")
callout(f"Random Forest and gradient boosting are tied in cross-validation (differences smaller than one SD). "
        f"Random Forest was kept because it's simpler to tune and explain. Cross-validation R² "
        f"({m['cv_compare']['Random Forest']['cv_r2_mean']:.3f}) matches test R² ({rf['R2']:.3f}), so the model "
        f"is not overfitting. Linear regression reaches only {m['test']['Linear Regression']['R2']:.3f} because the "
        f"relationships are curved.", "key")

st.header("What the predictions look like")
c1, c2 = st.columns([1.3, 1])
with c1:
    fig = go.Figure(go.Histogram2d(x=preds["actual"], y=preds["pred_audio"], nbinsx=50, nbinsy=40,
                                   colorscale=[[0, "#FFFFFF"], [0.02, "#E3F3EA"], [1, ACCENT]], showscale=False,
                                   hovertemplate="actual %{x} · predicted %{y}: %{z} songs<extra></extra>"))
    fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(color=NEUTRAL_DARK, dash="dash"),
                             hoverinfo="skip", showlegend=False))
    fig.update_layout(title="Predicted vs actual popularity (test set, audio-only model)",
                      xaxis=dict(title="Actual", range=[0, 100]), yaxis=dict(title="Predicted", range=[0, 100]))
    show(fig, 400)
with c2:
    ps = m["pred_spread"]
    st.markdown(f"""
**Reading the chart:** a perfect model would put every song on the dashed line.

- Predictions cluster in a narrow band around the average, while actual popularity spans 0–100.
- Spread of predictions: SD **{ps['pred_sd']:.1f}** vs **{ps['actual_sd']:.1f}** for actual popularity.
- The model almost never predicts a hit or a flop. With weak information, it plays it safe.
""")
    callout("<b>Implication:</b> audio can flag songs that sound like typical under- or over-performers, but it "
            "cannot spot breakout hits.", "warn")

st.header("Which features the model relies on")
c1, c2 = st.columns([1.3, 1])
with c1:
    d = imp.sort_values("mean")
    fig = go.Figure(go.Bar(x=d["mean"], y=[LABELS[i] for i in d.index], orientation="h",
                           error_x=dict(type="data", array=d["std"], color=NEUTRAL_DARK),
                           marker_color=[ACCENT if v >= 0.05 else NEUTRAL for v in d["mean"]],
                           hovertemplate="%{y}: R² drops by %{x:.4f}<extra></extra>"))
    fig.update_layout(title="Permutation importance (test set)", xaxis_title="Drop in test R² when shuffled",
                      yaxis_title="")
    show(fig, 430)
with c2:
    st.markdown(f"""
**Method:** shuffle one feature, re-score the model on the test set, and measure how much R² drops. This is
measured on unseen data, unlike the built-in importance, which is biased toward continuous features.

- **Acousticness** and **instrumentalness** carry the most signal.
- Key, mode and time signature contribute almost nothing.
- Importance says the model *uses* a feature, not which direction it pushes or that it *causes* popularity.
""")
    fsel = fs["cv_r2"]
    st.caption(f"Feature-selection check (CV R²): all features {fsel['all 14 features']:.4f} · "
               f"drop loudness {fsel['drop loudness']:.4f} · drop acousticness {fsel['drop acousticness']:.4f} · "
               f"drop key/mode/time signature {fsel['drop key, mode, time_signature']:.4f}.")

st.header("What does genre add?")
c1, c2 = st.columns([1.3, 1])
order = ["Audio only", "Genre only", "Audio + genre", "Audio + genre (no mood/context lists)"]
with c1:
    d = lad.loc[order]
    xlab = ["Audio only", "Genre only", "Audio + genre", "Audio + genre<br>(no mood lists)"]
    fig = go.Figure(go.Bar(x=xlab, y=d["R2"], marker_color=[NEUTRAL, ACCENT, ACCENT, ACCENT_SOFT],
                           text=[f"R² {r:.3f}<br>MAE {a:.1f}" for r, a in zip(d["R2"], d["MAE"])],
                           textposition="outside", cliponaxis=False))
    fig.update_layout(title="Same model and split, different feature sets", yaxis=dict(title="Test R²", range=[0, 0.55]),
                      xaxis=dict(title="", tickangle=0))
    show(fig, 380)
with c2:
    g, a, ag = lad.loc["Genre only", "R2"], lad.loc["Audio only", "R2"], lad.loc["Audio + genre", "R2"]
    st.markdown(f"""
- Genre alone explains **{g / a:.1f}×** more than audio alone.
- Once genre is known, audio adds only **{ag - g:.3f}** R².
- Inside a genre (popularity rank within its list as the target), audio explains **{m['robust']['r2_within_genre']:.3f}**.
""")
    callout("<b>Caveat:</b> \"genre\" here means the Spotify genre lists a track was found in, not a genre tag a "
            "label assigns. Spotify may favour already-popular tracks in those lists, so the genre results are "
            "likely optimistic. Removing the seven mood/context lists only lowers R² to "
            f"{lad.loc['Audio + genre (no mood/context lists)', 'R2']:.3f}.", "warn")

st.header("Where the audio-only model fails")
c1, c2 = st.columns(2)
for col, data, title, color in [(c1, pg.head(8), "Most accurate genre lists", ACCENT),
                                (c2, pg.tail(8), "Least accurate genre lists", WARN)]:
    with col:
        d = data.sort_values("MAE", ascending=(color == WARN))
        fig = go.Figure(go.Bar(x=d["MAE"], y=d.index, orientation="h", marker_color=color,
                               customdata=np.stack([d["mean_actual"], d["n"]], axis=1),
                               hovertemplate="%{y}: MAE %{x:.1f} · actual mean %{customdata[0]:.1f} · "
                                             "%{customdata[1]} test songs<extra></extra>"))
        fig.update_layout(title=title, xaxis=dict(title="MAE (points)", range=[0, 40]), yaxis_title="")
        show(fig, 320)
callout("Errors are very uneven: about 5 points for some niche genres, but 33–37 points for broad mainstream lists "
        "(pop, rock, dance, soul) and latin. A single overall MAE hides this, and audio-only predictions are nearly "
        "useless for labels working in those genres.", "warn")

st.header("Limitations of the models")
st.markdown("""
- The strongest real drivers (marketing, artist fame, playlist placement, release date) are not in the data, which
  caps achievable accuracy. Tuning moved R² by only about 0.01.
- Popularity is a single Spotify snapshot (c. 2022–23) from a genre-quota sample, not a sample of real listening.
- Results are associations, not causes.
- Genre-based results use Spotify's genre lists, so they are likely optimistic.
""")
