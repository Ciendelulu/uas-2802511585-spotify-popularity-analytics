import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components import data as D
from components.ui import ACCENT, DIVERGING, NEUTRAL, NEUTRAL_DARK, callout, page_header, show

LABELS = {"danceability": "Danceability", "energy": "Energy", "loudness": "Loudness",
          "speechiness": "Speechiness", "acousticness": "Acousticness", "instrumentalness": "Instrumentalness",
          "liveness": "Liveness", "valence": "Valence", "tempo": "Tempo", "duration_min": "Duration (min)",
          "explicit": "Explicit", "popularity": "Popularity"}

s, gstats, corr, wg = D.songs(), D.table("genre_stats"), D.table("spearman_matrix"), D.table("within_genre_rho")
page_header("Analysis", "Exploratory analysis",
            "Four questions: where is popularity high, does any sound characteristic move with it, is the "
            "relationship a straight line, and does it hold inside each genre?")
if not D.require(s, gstats, corr, wg):
    st.stop()

t1, t2, t3, t4 = st.tabs(["Genre", "Audio vs popularity", "Correlations", "Inside each genre"])

with t1:
    n = st.slider("Genres to show at each end", 5, 20, 10)
    sel = pd.concat([gstats.head(n), gstats.tail(n)])
    fig = go.Figure(go.Bar(
        x=sel["mean"], y=sel.index, orientation="h",
        marker_color=[NEUTRAL] * n + [ACCENT] * n,
        customdata=np.stack([sel["median"], sel["size"]], axis=1),
        hovertemplate="%{y}<br>mean %{x:.1f} · median %{customdata[0]:.0f} · %{customdata[1]:,} songs<extra></extra>"))
    fig.update_layout(title=f"Bottom {n} vs top {n} genre lists by mean popularity (song level)",
                      xaxis_title="Mean popularity", yaxis_title="")
    show(fig, 28 * 2 * n + 90)
    lo, hi = gstats.iloc[0], gstats.iloc[-1]
    callout(f"<b>Where a song competes matters.</b> Genre means range from {lo['mean']:.1f} "
            f"(<code>{gstats.index[0]}</code>) to {hi['mean']:.1f} (<code>{gstats.index[-1]}</code>). Part of this "
            f"reflects taste, and part reflects where Spotify has many users (Bollywood <code>pop-film</code> and "
            f"<code>k-pop</code> rank high). <code>latin</code> keeps a median of "
            f"{gstats.loc['latin', 'median']:.0f} even after cleaning, which suggests duplicates the title + artist "
            f"match missed.", "key")
    with st.expander("All 114 genre lists"):
        st.dataframe(gstats.sort_values("mean", ascending=False).round(1)
                     .rename(columns={"mean": "Mean", "median": "Median", "size": "Songs"}), width="stretch")

with t2:
    feats = ["energy", "acousticness", "duration_min", "danceability", "loudness", "instrumentalness",
             "valence", "speechiness", "liveness", "tempo"]
    feat = st.selectbox("Audio feature", feats, format_func=LABELS.get)
    v = s[[feat, "popularity"]].dropna()
    bins = pd.qcut(v[feat], 10, duplicates="drop")
    g = v.groupby(bins, observed=True).agg(mean_pop=("popularity", "mean"), n=("popularity", "size"),
                                           lo=(feat, "min"), hi=(feat, "max")).reset_index(drop=True)
    g["bin"] = np.arange(1, len(g) + 1)
    fig = go.Figure(go.Scatter(
        x=g["bin"], y=g["mean_pop"], mode="lines+markers", line=dict(color=ACCENT, width=3),
        marker=dict(size=9), customdata=np.stack([g["lo"], g["hi"], g["n"]], axis=1),
        hovertemplate="bin %{x}: values %{customdata[0]:.2f}–%{customdata[1]:.2f}<br>"
                      "mean popularity %{y:.1f} · %{customdata[2]:,} songs<extra></extra>"))
    fig.update_layout(title=f"Mean popularity across equal-sized bins of {LABELS[feat].lower()}",
                      xaxis=dict(title="Bin (1 = lowest values)", dtick=1), yaxis_title="Mean popularity")
    show(fig, 360)
    if len(g) < 10:
        st.caption(f"Only {len(g)} bins: many songs share the same value (e.g. instrumentalness = 0), "
                   "so tied values stay in one bin.")
    callout("<b>Extremes lose.</b> Energy, acousticness and duration form an inverted U: songs in the middle "
            "are most popular, and both ends are less popular. Danceability and loudness rise and then flatten, "
            "while instrumentalness falls once a track is mostly instrumental. A straight-line model cannot "
            "capture these shapes.", "key")

    st.subheader("Explicit vs not explicit")
    eg = D.table("explicit_groups")
    fig = px.box(s.assign(group=s["explicit"].map({0: "Not explicit", 1: "Explicit"})), x="group",
                 y="popularity", color="group", color_discrete_map={"Not explicit": NEUTRAL, "Explicit": ACCENT},
                 points=False)
    fig.update_layout(title="Popularity by explicit flag", xaxis_title="", yaxis_title="Popularity",
                      showlegend=False)
    show(fig, 340)
    st.caption(f"Median {eg.loc[1, 'median']:.0f} (explicit, {int(eg.loc[1, 'count']):,} songs) vs "
               f"{eg.loc[0, 'median']:.0f} (not explicit). The boxes overlap almost completely. "
               "See Statistical insights for the test.")

with t3:
    c = corr.rename(index=LABELS, columns=LABELS)
    fig = go.Figure(go.Heatmap(z=c.values, x=c.columns, y=c.index, zmin=-1, zmax=1, colorscale=DIVERGING,
                               text=np.round(c.values, 2), texttemplate="%{text}", textfont=dict(size=10),
                               hovertemplate="%{y} × %{x}: ρ = %{z:.2f}<extra></extra>"))
    fig.update_layout(title="Spearman rank correlations (song level)", yaxis=dict(autorange="reversed"))
    show(fig, 560)
    pc = corr["popularity"].drop("popularity")
    strongest = pc.abs().idxmax()
    callout(f"<b>No single feature predicts popularity.</b> The strongest link is {LABELS[strongest].lower()} "
            f"(ρ = {pc[strongest]:.2f}). Every other feature is between {pc.drop(strongest).min():.2f} and "
            f"{pc.drop(strongest).max():.2f}. Energy, loudness and acousticness are strongly related to each "
            f"other, which is checked for redundancy on the Statistical insights page.", "key")
    st.caption("Spearman is used instead of Pearson because several features are skewed and the relationships "
               "are not straight lines.")

with t4:
    long = wg.reset_index().melt(id_vars="genre", var_name="feature", value_name="rho")
    long["feature"] = long["feature"].map(LABELS)
    fig = px.strip(long, x="feature", y="rho", hover_name="genre", color_discrete_sequence=[ACCENT])
    fig.update_traces(marker=dict(size=7, opacity=0.6), jitter=0.45)
    fig.add_hline(y=0, line_color=NEUTRAL_DARK, line_width=1)
    fig.update_layout(title=f"Feature–popularity correlation inside each of {len(wg)} genre lists",
                      xaxis_title="", yaxis_title="Spearman ρ within one genre")
    show(fig, 420)
    summ = pd.DataFrame({"Positive in % of genres": (wg > 0).mean() * 100, "Lowest ρ": wg.min(),
                         "Highest ρ": wg.max()}).rename(index=LABELS).round(2)
    st.dataframe(summ, width="stretch")
    callout("<b>There is no universal hit sound.</b> Every feature is positively related to popularity in some "
            "genres and negatively in others. Many dots near zero may be noise (each genre has about 300–1,000 "
            "songs), but the spread from about −0.4 to +0.5 is far wider than noise alone. Hover over a dot to "
            "see its genre.", "key")
