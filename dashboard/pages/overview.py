import plotly.graph_objects as go
import streamlit as st

from components import data as D
from components.ui import (ACCENT, NEUTRAL, callout, fmt_int, fmt_pct, kpi_row, page_header, show)

m, s = D.metrics(), D.songs()
page_header("Executive overview", "Can the sound of a song predict its popularity?",
            "Record labels choose singles and set budgets before a song has any streams. This project tests "
            "how far a song's audio characteristics alone can predict its Spotify popularity, and how much "
            "knowing the genre adds.")
if not D.require(m, s):
    st.stop()

dq = m["data_quality"]
kpi_row([
    ("Rows in raw file", fmt_int(dq["raw_rows"]), "114 genre lists × 1,000"),
    ("Unique tracks", fmt_int(dq["track_level_rows"]), "valid Spotify track IDs"),
    ("Songs analysed", fmt_int(dq["song_level_rows"]), "after merging duplicate releases"),
    ("Genre lists", fmt_int(dq["genre_labels"]), "styles, moods and countries"),
], accent_first=True)
st.write("")
kpi_row([
    ("Average popularity", f"{s['popularity'].mean():.1f}", "song level, scale 0–100"),
    ("Average energy", f"{s['energy'].mean():.2f}", "scale 0–1"),
    ("Average danceability", f"{s['danceability'].mean():.2f}", "scale 0–1"),
    ("Explicit songs", fmt_pct(s["explicit"].mean()), f"{fmt_int(s['explicit'].sum())} songs"),
])

st.header("Key questions")
if D.has_models():
    from components.ui import stat_card
    sl = D.table("prescriptive_shortlist", index=False)
    k_cols = st.columns(3)
    s10 = sl[sl["capacity"] == 0.10].set_index("strategy") if sl is not None else None
    with k_cols[0]:
        stat_card("KQ1 · Descriptive", [
            ("Question", "How is popularity distributed across genres and sound, and how much do duplicates distort it?"),
            ("Finding", f"Genre explains ~{m['kruskal']['song_level']['epsilon_squared']:.0%} of popularity-rank "
                        f"variation; zeros fall from {fmt_pct(dq['zero_share_raw'])} to {fmt_pct(dq['zero_share_songs'])} "
                        "after merging duplicates."),
            ("Pages", "Data quality · Exploratory analysis · Statistical insights")], chip=("descriptive", "gray"))
    with k_cols[1]:
        stat_card("KQ2 · Predictive", [
            ("Question", "How well can popularity be predicted for new artists, and what does genre add?"),
            ("Finding", f"Audio only R² {m['ladder']['Audio only']['R2']:.2f}; genre only "
                        f"{m['ladder']['Genre only']['R2']:.2f}; both {m['ladder']['Audio + genre']['R2']:.2f}."),
            ("Page", "Predictive analytics")], chip=("predictive", "gray"))
    with k_cols[2]:
        if s10 is not None:
            stat_card("KQ3 · Prescriptive", [
                ("Question", "With a limited promotion budget, which shortlisting rule should A&R use?"),
                ("Finding", f"10% budget: genre-informed ranking {s10.loc['Genre-informed score', 'hit_rate']:.0%} hits "
                            f"vs {s10.loc['Random selection (baseline)', 'hit_rate']:.0%} random "
                            f"({s10.loc['Genre-informed score', 'lift']:.1f}×)."),
                ("Page", "Decision simulator")], chip=("prescriptive", "green"))

st.header("The answer in one chart")
if D.has_models():
    lad, rob = m["ladder"], m["robust"]["r2_within_genre"]
    rows = [("Audio only", lad["Audio only"]["R2"], NEUTRAL),
            ("Genre only", lad["Genre only"]["R2"], ACCENT),
            ("Audio + genre", lad["Audio + genre"]["R2"], ACCENT),
            ("Audio, within one genre", rob, NEUTRAL)]
    fig = go.Figure(go.Bar(
        y=[r[0] for r in rows][::-1], x=[r[1] for r in rows][::-1], orientation="h",
        marker_color=[r[2] for r in rows][::-1], text=[f"{r[1]:.2f}" for r in rows][::-1],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: R² = %{x:.3f}<extra></extra>"))
    fig.update_layout(title="Share of popularity variation explained on unseen artists (test R²)",
                      xaxis=dict(range=[0, 0.5], title="R² (0 = no better than guessing the average)"),
                      yaxis=dict(title=""), showlegend=False)
    show(fig, 300)
    added = lad["Audio + genre"]["R2"] - lad["Genre only"]["R2"]
    callout(f"<b>Sound mostly tells the model which genre a song is.</b> Genre alone explains "
            f"{lad['Genre only']['R2']:.2f} of the variation. Adding all 14 audio features on top raises that by "
            f"only {added:.2f}. Inside a genre, audio explains {rob:.2f}.", "key")
else:
    st.info(D.SETUP_HINT)

st.header("Executive summary")
if D.has_models():
    t = m["test"]["Random Forest (tuned)"]; b = m["test"]["Baseline"]
    st.markdown(f"""
1. **Sound alone is a weak predictor.** The best audio-only model (Random Forest) explains **{t['R2']:.0%}** of
   popularity variation for artists it has never seen. Its average error is **{t['MAE']:.1f} points**, against
   **{b['MAE']:.1f}** for simply guessing the average.
2. **Genre matters far more than sound.** Genre alone reaches R² **{m['ladder']['Genre only']['R2']:.2f}**.
   Popularity ranks differ strongly between genre lists (ε² = {m['kruskal']['song_level']['epsilon_squared']:.2f}).
3. **There is no universal hit sound.** Each audio feature helps popularity in some genres and hurts it in others,
   and extremes (very high or very low energy, acousticness, duration) do worst.
4. **The data needed cleaning before it could be trusted.** {fmt_pct(dq['zero_share_raw'])} of rows had popularity 0,
   mostly duplicate releases. After merging duplicates, {fmt_pct(dq['zero_share_songs'])} remain.
""")
callout("<b>How to read the results:</b> every model was tested on artists it never saw during training, "
        "so the numbers reflect predicting <i>new</i> releases. All findings are associations, not causes. "
        "\"Genre\" means Spotify's genre lists, so genre-based results are likely optimistic.", "note")
