import plotly.express as px
import streamlit as st

from components import data as D
from components.ui import ACCENT, NEUTRAL_DARK, callout, fmt_int, kpi_row, page_header, show

FEATURE_LABELS = {
    "danceability": "Danceability (0–1)", "energy": "Energy (0–1)", "loudness": "Loudness (dB)",
    "speechiness": "Speechiness (0–1)", "acousticness": "Acousticness (0–1)",
    "instrumentalness": "Instrumentalness (0–1)", "liveness": "Liveness (0–1)", "valence": "Valence (0–1)",
    "tempo": "Tempo (BPM)", "duration_min": "Duration (minutes)",
}

s = D.songs()
page_header("Data", "Dataset explorer",
            "Search and filter the 81,206 cleaned songs (one row per song: the most-played version, "
            "with every genre list it appeared in).")
if not D.require(s):
    st.stop()

all_genres = sorted({g for lst in s["genre_list"] for g in lst})
with st.container(border=True):
    c1, c2, c3, c4 = st.columns([2.2, 2.2, 1.6, 1.1])
    q = c1.text_input("Search title or artist", placeholder="e.g. Taylor Swift, Bohemian")
    genres = c2.multiselect("Genre lists", all_genres, placeholder="All genres")
    pop = c3.slider("Popularity", 0, 100, (0, 100))
    explicit = c4.selectbox("Explicit", ["All", "Explicit only", "Not explicit"])
    with st.expander("Audio feature ranges"):
        fcols = st.columns(3)
        ranges = {}
        for i, f in enumerate(["danceability", "energy", "acousticness", "instrumentalness", "valence", "speechiness"]):
            ranges[f] = fcols[i % 3].slider(FEATURE_LABELS[f], 0.0, 1.0, (0.0, 1.0), 0.05)

f = s[(s["popularity"] >= pop[0]) & (s["popularity"] <= pop[1])]
if q.strip():
    ql = q.strip().lower()
    f = f[f["track_name"].str.lower().str.contains(ql, regex=False, na=False)
          | f["artists"].str.lower().str.contains(ql, regex=False, na=False)]
if genres:
    sel = set(genres)
    f = f[f["genre_list"].map(lambda lst: bool(sel.intersection(lst)))]
if explicit != "All":
    f = f[f["explicit"] == (1 if explicit == "Explicit only" else 0)]
for col, (lo, hi) in ranges.items():
    if (lo, hi) != (0.0, 1.0):
        f = f[(f[col] >= lo) & (f[col] <= hi)]

if f.empty:
    st.warning("No songs match these filters. Widen the ranges or clear the search.")
    st.stop()

kpi_row([
    ("Matching songs", fmt_int(len(f)), f"{len(f) / len(s):.1%} of all songs"),
    ("Average popularity", f"{f['popularity'].mean():.1f}", f"all songs: {s['popularity'].mean():.1f}"),
    ("Median popularity", f"{f['popularity'].median():.0f}", f"all songs: {s['popularity'].median():.0f}"),
    ("Unique main artists", fmt_int(f["main_artist"].nunique()), ""),
])

st.header("Songs")
show_n = 1000
view = f.sort_values("popularity", ascending=False).head(show_n)
view = view.assign(artists=view["artists"].str.replace(";", ", ", regex=False))
st.dataframe(
    view[["track_name", "artists", "album_name", "genres", "popularity", "danceability", "energy",
          "acousticness", "instrumentalness", "valence", "tempo", "duration_min", "explicit"]],
    width="stretch", height=420, hide_index=True,
    column_config={
        "track_name": st.column_config.TextColumn("Title", width="medium"),
        "artists": st.column_config.TextColumn("Artist(s)", width="medium"),
        "album_name": st.column_config.TextColumn("Album"),
        "genres": st.column_config.TextColumn("Genre lists"),
        "popularity": st.column_config.ProgressColumn("Popularity", min_value=0, max_value=100, format="%d"),
        "danceability": st.column_config.NumberColumn("Dance", format="%.2f"),
        "energy": st.column_config.NumberColumn("Energy", format="%.2f"),
        "acousticness": st.column_config.NumberColumn("Acoustic", format="%.2f"),
        "instrumentalness": st.column_config.NumberColumn("Instrum.", format="%.2f"),
        "valence": st.column_config.NumberColumn("Valence", format="%.2f"),
        "tempo": st.column_config.NumberColumn("Tempo", format="%.0f"),
        "duration_min": st.column_config.NumberColumn("Minutes", format="%.1f"),
        "explicit": st.column_config.CheckboxColumn("Explicit"),
    })
if len(f) > show_n:
    st.caption(f"Showing the {show_n:,} most popular of {len(f):,} matching songs. Charts below use all matches.")

st.header("Distributions")
c1, c2 = st.columns(2)
with c1:
    fig = px.histogram(f, x="popularity", nbins=50, color_discrete_sequence=[ACCENT])
    fig.update_layout(title="Popularity", xaxis_title="Popularity (0–100)", yaxis_title="Songs", bargap=0.05)
    show(fig, 340)
with c2:
    gc = f["genre_list"].explode().value_counts().head(20).sort_values()
    fig = px.bar(x=gc.values, y=gc.index, orientation="h", color_discrete_sequence=[NEUTRAL_DARK])
    fig.update_layout(title="Most common genre lists (top 20)", xaxis_title="Songs", yaxis_title="")
    show(fig, 340)

feat = st.selectbox("Audio feature", list(FEATURE_LABELS), format_func=FEATURE_LABELS.get, index=1)
fig = px.histogram(f, x=feat, nbins=50, color_discrete_sequence=[ACCENT])
fig.update_layout(title=f"Distribution of {FEATURE_LABELS[feat].split(' (')[0].lower()}",
                  xaxis_title=FEATURE_LABELS[feat], yaxis_title="Songs", bargap=0.05)
show(fig, 320)
callout("A song can belong to several genre lists, so genre counts add up to more than the number of songs.", "note")
