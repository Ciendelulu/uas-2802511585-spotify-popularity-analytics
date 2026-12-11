import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from components import data as D
from components.ui import (ACCENT, NEUTRAL, NEUTRAL_DARK, WARN, callout, fmt_int, fmt_pct, kpi_row,
                           page_header, show)

m, s, raw_counts = D.metrics(), D.songs(), D.table("raw_popularity_counts")
page_header("Data", "Data quality",
            "Before modeling, the raw file needed one major correction: the same song appears many times, "
            "and the extra copies distort the target.")
if not D.require(m, s, raw_counts):
    st.stop()
dq, inv = m["data_quality"], m["invalid_checks"]
n_df = m["kruskal"]["raw_rows"]["n"]

st.header("From 114,000 rows to 81,206 songs")
steps = [("Raw rows", dq["raw_rows"]),
         ("Valid unique rows", n_df),
         ("Unique tracks", dq["track_level_rows"]),
         ("Unique songs", dq["song_level_rows"])]
fig = go.Figure(go.Funnel(y=[x[0] for x in steps], x=[x[1] for x in steps], texttemplate="%{value:,}", textfont=dict(size=13),
                          marker=dict(color=[NEUTRAL, NEUTRAL, NEUTRAL_DARK, ACCENT]),
                          connector=dict(line=dict(color="#E0E2DD"))))
fig.update_layout(title="Cleaning funnel", margin=dict(l=140))
show(fig, 300)
st.markdown(f"""
- **{dq['raw_rows'] - n_df:,} rows removed** as one broken record (no title or artist) plus
  {dq['exact_duplicate_rows']} exact duplicates.
- **Same track in several genre lists:** {dq['track_ids_multi_genre']:,} track IDs appear in more than one list
  (up to {dq['max_genres_one_track']}). They were merged and every genre was kept. The file is sorted by genre, so a
  naive `drop_duplicates()` would keep {dq['naive_dedup_acoustic']:,} `acoustic` tracks but only
  {dq['naive_dedup_reggaeton']} `reggaeton` ones.
- **Same song under several track IDs** (single, album, compilation): {dq['extra_versions']:,} extra versions were
  merged, keeping the most-played version.
""")

st.header("Why the duplicates matter: fake zeros")
c1, c2 = st.columns([1.5, 1])
with c1:
    rc = raw_counts["count"]
    sc = s["popularity"].value_counts().sort_index()
    fig = make_subplots(rows=1, cols=2, subplot_titles=(f"Raw file ({fmt_int(dq['raw_rows'])} rows)",
                                                        f"Song level ({fmt_int(dq['song_level_rows'])} songs)"))
    fig.add_bar(x=rc.index, y=rc.values, marker_color=NEUTRAL, row=1, col=1, name="raw",
                hovertemplate="popularity %{x}: %{y:,} rows<extra></extra>")
    fig.add_bar(x=sc.index, y=sc.values, marker_color=ACCENT, row=1, col=2, name="songs",
                hovertemplate="popularity %{x}: %{y:,} songs<extra></extra>")
    fig.update_layout(showlegend=False, bargap=0, title="Popularity before and after merging duplicates")
    fig.update_xaxes(title_text="Popularity")
    show(fig, 340)
with c2:
    share = pd.Series({"Single version": dq["zero_share_single_version"],
                       "Several versions": dq["zero_share_multi_version"]})
    fig = go.Figure(go.Bar(x=share.values * 100, y=share.index, orientation="h",
                           marker_color=[NEUTRAL, WARN], text=[fmt_pct(v, 0) for v in share.values],
                           textposition="outside", cliponaxis=False))
    fig.update_layout(title="Track IDs with popularity = 0", xaxis=dict(title="%", range=[0, 50]))
    show(fig, 340)
callout(f"<b>{fmt_pct(dq['zero_share_multi_version'], 0)} of tracks belonging to a multi-version song have "
        f"popularity 0, vs {fmt_pct(dq['zero_share_single_version'], 0)} for single-version songs.</b> Spotify rates "
        f"duplicate releases independently, and listeners mostly play one version. Merging cut the zero share from "
        f"{fmt_pct(dq['zero_share_raw'])} to {fmt_pct(dq['zero_share_songs'])} without moving the median "
        f"({dq['median_pop_raw']:.0f} → {dq['median_pop_songs']:.0f}).", "key")

st.header("Other checks and decisions")
checks = pd.DataFrame([
    ("Missing title / artist", dq["missing_rows"], "Dropped (broken record, 0-minute duration)"),
    ("Tempo = 0", inv["tempo == 0"], "Set to missing; median imputed inside the model pipeline"),
    ("Time signature 0 or 1 (valid range 3–7)", inv["time_signature 0 or 1"], "Set to missing; imputed the same way"),
    ("Duration > 10 min", inv["duration > 10 min"], "Kept: real long pieces and DJ mixes"),
    ("Duration < 1 min", inv["duration < 1 min"], "Kept: real interludes"),
    ("Loudness > 0 dB", inv["loudness > 0 dB"], "Kept: possible with heavy mastering"),
    ("Speechiness > 0.66 (mostly spoken)", inv["speechiness > 0.66"],
     f"Kept: {inv['speechiness > 0.66 in comedy']} are stand-up comedy, a real catalogue segment"),
], columns=["Check (raw rows)", "Rows", "Decision"])
st.dataframe(checks, hide_index=True, width="stretch")
st.markdown(f"""
- **Outliers were not removed.** The IQR rule flags many instrumental and spoken tracks, but these are real
  market segments, and the Random Forest is not distorted by extreme values.
- **Genre labels overlap.** `singer-songwriter` and `songwriter` contain the same 1,000 tracks, and seven labels
  are moods or contexts (`chill`, `sad`, `study`…), so genres are kept as a multi-label set per song.
- **Artist concentration.** {m['artists']['unique_main_artists']:,} main artists; the top 1% produce
  {fmt_pct(m['artists']['top1pct_share'])} of songs. Songs by one artist are not independent, so the train/test
  split is grouped by artist.
""")

if "sensitivity_info" in m:
    st.header("Does the de-duplication choice change the results?")
    sens = D.table("sensitivity")
    si = m["sensitivity_info"]
    st.markdown(f"Keeping the **most-played** version selects on the target. As a check, every key model was "
                f"re-run keeping the **median** version instead (zero share {fmt_pct(si['zero_share'])}, "
                f"mean popularity {si['mean_pop']:.1f} vs {si['mean_pop_main']:.1f}).")
    tbl = sens.rename(columns={"r2_main": "R² (most-played version)", "r2_median_version": "R² (median version)",
                               "mae_median_version": "MAE (median version)"})
    st.dataframe(tbl[["R² (most-played version)", "R² (median version)", "MAE (median version)"]].round(3),
                 width="stretch")
    callout("R² moves by about 0.01 and the ranking is unchanged: genre ≫ audio, and audio adds little on top "
            "of genre. The conclusions do not depend on this choice.", "key")
