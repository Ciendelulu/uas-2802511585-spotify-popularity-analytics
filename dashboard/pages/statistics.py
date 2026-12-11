import plotly.graph_objects as go
import streamlit as st

from components import data as D
from components.ui import ACCENT, NEUTRAL, callout, page_header, show, stat_card

LABELS = {"danceability": "Danceability", "energy": "Energy", "loudness": "Loudness",
          "speechiness": "Speechiness", "acousticness": "Acousticness", "instrumentalness": "Instrumentalness",
          "liveness": "Liveness", "valence": "Valence", "tempo": "Tempo", "duration_min": "Duration",
          "explicit": "Explicit", "mode": "Mode (major)"}

m, sp, vif, coef = D.metrics(), D.table("spearman_tests"), D.table("vif"), D.table("ols_coefficients")
page_header("Analysis", "Statistical insights",
            "Each test answers one business question. With 81,206 songs almost everything is "
            "\"statistically significant\", so the cards focus on how big each effect is.")
if not D.require(m, sp, vif, coef):
    st.stop()

callout("<b>Statistical vs practical significance.</b> A tiny p-value only says an effect is probably not zero. "
        "With 81,206 songs, even a correlation of 0.02 passes that bar. What matters for a business decision is "
        "the size of the effect: how many popularity points, or what share of variation, it accounts for. "
        "Songs by the same artist are not independent, so p-values here are also too optimistic.", "note")

st.header("1 · Does any single audio feature track popularity?")
c1, c2 = st.columns([1.25, 1])
with c1:
    d = sp.sort_values("rho_squared_pct")
    fig = go.Figure(go.Bar(x=d["rho_squared_pct"], y=[LABELS[i] for i in d.index], orientation="h",
                           marker_color=[ACCENT if v == d["rho_squared_pct"].max() else NEUTRAL for v in d["rho_squared_pct"]],
                           customdata=d[["rho", "p_value"]].values,
                           hovertemplate="%{y}: ρ = %{customdata[0]:.3f}, ρ² = %{x:.2f}%, p = %{customdata[1]:.1e}<extra></extra>"))
    fig.update_layout(title="Share of popularity rank variation explained by each feature (ρ², %)",
                      xaxis_title="ρ² (%)", yaxis_title="")
    show(fig, 380)
with c2:
    top = sp["rho_squared_pct"].idxmax()
    n_sig = int((sp["p_value"] < 0.05).sum())
    stat_card("Spearman rank correlation", [
        ("Question", "Is each feature consistently linked to higher or lower popularity?"),
        ("Hypotheses", "H0: ρ = 0 · H1: ρ ≠ 0 · α = 0.05"),
        ("Result", f"{n_sig} of {len(sp)} features significant. Largest ρ² = <b>{sp.loc[top, 'rho_squared_pct']:.1f}%</b> "
                   f"({LABELS[top].lower()}, ρ = {sp.loc[top, 'rho']:.2f})."),
        ("Meaning", "Significant, but each feature explains at most a few percent."),
        ("For the business", "There is no single audio lever that makes a song popular."),
    ], chip=("small effects", "gray"))

st.header("2 · Do explicit songs perform differently?")
e = m["explicit_test"]
stat_card("Mann-Whitney U test + cluster bootstrap", [
    ("Question", "Do explicit and non-explicit songs differ in popularity?"),
    ("Hypotheses", "H0: same distribution · H1: different (two-sided) · α = 0.05"),
    ("Why this test", "Popularity is bounded (0–100) and the groups are very unequal in size, so a rank-based test "
                      "is safer than a t-test."),
    ("Result", f"Explicit songs average <b>{e['mean_diff']:+.1f} points</b> (95% CI {e['ci_cluster'][0]:.1f} to "
               f"{e['ci_cluster'][1]:.1f}, resampling artists). p = {e['p_value']:.1e}. Effect size r = "
               f"{e['rank_biserial']:.2f} (small)."),
    ("Meaning", "Reject H0, but the effect is small. Resampling individual songs would give a falsely narrow "
                f"interval ({e['ci_naive'][0]:.1f} to {e['ci_naive'][1]:.1f})."),
    ("For the business", "Explicit content clusters in hip-hop and pop. This is an association, not a reason to add "
                         "explicit lyrics."),
], chip=("small effect", "gray"))

st.header("3 · How much does genre matter?")
k = m["kruskal"]["song_level"]
stat_card("Kruskal-Wallis test", [
    ("Question", "Does popularity differ between the 114 genre lists?"),
    ("Hypotheses", "H0: all genres have the same distribution · H1: at least one differs · α = 0.05"),
    ("Why this test", "A non-parametric one-way ANOVA: no normality or equal-variance assumption."),
    ("Result", f"H = {k['H']:,.0f}, df = {k['df']}, p < 0.001. Effect size <b>ε² = {k['epsilon_squared']:.2f}</b>."),
    ("Meaning", f"Genre accounts for roughly {k['epsilon_squared']:.0%} of the variation in popularity ranks, about "
                f"{k['epsilon_squared'] * 100 / sp['rho_squared_pct'].max():.0f}× the best single audio feature. "
                "Songs in several lists count once per list, so treat this as indicative."),
    ("For the business", "Which market a song is released into matters far more than any one sound characteristic."),
], chip=("large effect", "green"))

st.header("4 · Are the audio features redundant?")
c1, c2 = st.columns([1, 1.2])
with c1:
    v = vif["VIF"].sort_values()
    fig = go.Figure(go.Bar(x=v.values, y=[LABELS[i] for i in v.index], orientation="h", marker_color=NEUTRAL))
    fig.add_vline(x=5, line_dash="dash", line_color="#C7801A", annotation_text="concern at 5",
                  annotation_position="top")
    fig.update_layout(title="Variance inflation factor", xaxis=dict(title="VIF", range=[0, 6]), yaxis_title="")
    show(fig, 360)
with c2:
    stat_card("Variance inflation factor (VIF)", [
        ("Question", "Are some features so correlated that their separate effects can't be estimated?"),
        ("Rule of thumb", "Below 5 is fine, 5–10 is a concern, above 10 is serious."),
        ("Result", f"Highest: {LABELS[vif['VIF'].idxmax()].lower()} {vif['VIF'].max():.1f}. All below 5."),
        ("Meaning", "Energy, loudness and acousticness are related but not redundant. Removing loudness or "
                    "acousticness lowers model accuracy (see Predictive analytics)."),
    ], chip=("acceptable", "green"))

st.header("5 · How far does a straight-line model get?")
o = m["ols"]
c1, c2 = st.columns([1.2, 1])
with c1:
    cc = coef.sort_values("coef_per_1SD")
    fig = go.Figure(go.Bar(x=cc["coef_per_1SD"], y=[LABELS[i] for i in cc.index], orientation="h",
                           marker_color=[ACCENT if x > 0 else NEUTRAL for x in cc["coef_per_1SD"]],
                           customdata=cc["p_value"],
                           hovertemplate="%{y}: %{x:+.2f} points per 1 SD (p = %{customdata:.3f})<extra></extra>"))
    fig.update_layout(title="Popularity points per 1 standard deviation increase (OLS)",
                      xaxis_title="Points", yaxis_title="")
    show(fig, 400)
with c2:
    stat_card("Multiple linear regression (OLS, robust standard errors)", [
        ("Question", "Can a weighted sum of audio features explain popularity?"),
        ("Result", f"<b>R² = {o['r2']:.3f}</b> (n = {o['n']:,}). Largest effect: instrumentalness "
                   f"{coef.loc['instrumentalness', 'coef_per_1SD']:+.1f} points per SD."),
        ("Assumptions", f"Residuals roughly symmetric (skew {o['resid_skew']:.2f}). Robust (HC3) errors handle "
                        "unequal variance. Main failure: the relationships aren't linear (inverted U)."),
        ("Why it differs from the model page", "This R² is measured on the fitted data. On unseen artists, linear "
                                               "regression scores lower, which is expected."),
        ("For the business", "Effects of 1–4 points on a 0–100 scale are small. A straight-line \"hit formula\" "
                             "doesn't exist in this data."),
    ], chip=("weak fit", "amber"))
