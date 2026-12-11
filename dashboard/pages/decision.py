"""Prescriptive analytics: shortlist decision simulator (Step 4C of the notebook)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components import data as D
from components.ui import (ACCENT, NEUTRAL, NEUTRAL_DARK, callout, kpi_row, page_header, show)

RULES = {"Random selection": None, "Audio-only score": "pred_audio", "Genre-informed score": "pred_audio_genre"}
COLORS = {"Random selection": NEUTRAL, "Audio-only score": NEUTRAL_DARK, "Genre-informed score": ACCENT}

page_header("Decisions", "Decision simulator",
            "An A&R team can promote only part of its candidate songs. Choose a budget and a rule to see how many "
            "hits the shortlist would contain. Every number is measured on songs by artists the models never saw.")
preds, sl, wg = D.test_predictions(), D.table("prescriptive_shortlist", index=False), D.table("prescriptive_within_genre")
if not D.require(preds, sl, wg):
    st.stop()

t = preds.copy()
t["genre_list"] = t["genres"].str.split("; ")
all_genres = sorted({g for lst in t["genre_list"] for g in lst})

with st.container(border=True):
    c1, c2, c3 = st.columns([1.4, 1, 1.6])
    k = c1.slider("Promotion budget: share of candidates shortlisted", 1, 50, 10, format="%d%%") / 100
    thr = c2.selectbox("A hit means popularity of at least", [50, 60, 70], index=1)
    genre = c3.selectbox("Candidate pool", ["All genres (mixed pool)"] + all_genres,
                         help="Pick one genre to see the situation of a label that works inside a single genre.")

pool = t if genre.startswith("All") else t[t["genre_list"].map(lambda l: genre in l)]
hits = (pool["actual"] >= thr).values
n_sel = max(1, int(len(pool) * k))
if len(pool) < 50 or hits.sum() < 5:
    st.warning(f"This pool has {len(pool)} test songs but only {int(hits.sum())} hits at this threshold, too few "
               "to judge a rule. Pick another genre, a lower threshold or the mixed pool.")
    st.stop()


def evaluate(col):
    if col is None:
        return hits.mean(), k, pool["actual"].mean()
    idx = np.argsort(-pool[col].values, kind="stable")[:n_sel]
    return hits[idx].mean(), hits[idx].sum() / hits.sum(), pool["actual"].values[idx].mean()


res = {name: evaluate(col) for name, col in RULES.items()}
base = res["Random selection"][0]
best_name = "Genre-informed score" if genre.startswith("All") else "Audio-only score"
kpi_row([
    ("Candidates in pool", f"{len(pool):,}", f"{n_sel:,} shortlisted ({k:.0%})"),
    ("Random selection", f"{base:.1%}", "hit rate (no analytics)"),
    ("Audio-only score", f"{res['Audio-only score'][0]:.1%}", f"lift {res['Audio-only score'][0] / base:.2f}×"),
    ("Genre-informed score", f"{res['Genre-informed score'][0]:.1%}", f"lift {res['Genre-informed score'][0] / base:.2f}×"),
], accent_first=False)

st.write("")
c1, c2 = st.columns([1.35, 1])
with c1:
    ks = np.arange(1, 51) / 100
    fig = go.Figure()
    for name, col in RULES.items():
        if col is None:
            y = np.full(len(ks), base * 100)
        else:
            order = np.argsort(-pool[col].values, kind="stable")
            cum = np.cumsum(hits[order])
            y = [cum[max(1, int(len(pool) * kk)) - 1] / max(1, int(len(pool) * kk)) * 100 for kk in ks]
        fig.add_trace(go.Scatter(x=ks * 100, y=y, name=name, mode="lines",
                                 line=dict(color=COLORS[name], width=3 if col else 2, dash=None if col else "dash"),
                                 hovertemplate=f"{name}<br>top %{{x:.0f}}%: %{{y:.1f}}% hits<extra></extra>"))
    fig.add_vline(x=k * 100, line_color="#C7801A", line_dash="dot", annotation_text="your budget",
                  annotation_position="top right", annotation_font_color="#C7801A")
    fig.update_layout(title="Hit rate of the shortlist at every budget",
                      xaxis_title="Share of candidates shortlisted (%)", yaxis_title="Hits in shortlist (%)",
                      legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="left", x=0),
                      margin=dict(t=56, b=10))
    show(fig, 420)
with c2:
    hits_per_1000 = {n: r[0] * 1000 * k for n, r in res.items()}
    st.markdown(f"""
**What this budget means for 1,000 candidate songs** ({k:.0%} = {int(1000 * k)} shortlisted):

| Rule | Expected hits | Share of all hits found |
|---|---|---|
| Random selection | {hits_per_1000['Random selection']:.0f} | {res['Random selection'][1]:.0%} |
| Audio-only score | {hits_per_1000['Audio-only score']:.0f} | {res['Audio-only score'][1]:.0%} |
| Genre-informed score | {hits_per_1000['Genre-informed score']:.0f} | {res['Genre-informed score'][1]:.0%} |
""")
    if genre.startswith("All"):
        callout(f"<b>Recommended rule (R1):</b> rank by the genre-informed score. At this budget it finds "
                f"{res['Genre-informed score'][0] / base:.1f}× as many hits per slot as random picking.", "key")
    else:
        row = wg.loc[genre] if genre in wg.index else None
        if row is not None and row["lift_ci_low"] > 1:
            callout(f"<b>Rule R4:</b> in <code>{genre}</code>, audio ranking has a proven advantage (20% budget, hit = 60+) "
                    f"(lift {row['lift']:.2f}, 95% CI {row['lift_ci_low']:.2f}–{row['lift_ci_high']:.2f}). "
                    "Use it as a first screen.", "key")
        elif row is not None:
            callout(f"<b>Rule R4:</b> in <code>{genre}</code>, audio ranking is <b>not</b> reliably better than random "
                    f"(lift {row['lift']:.2f} at a 20% budget and hit = 60+, 95% CI {row['lift_ci_low']:.2f}–{row['lift_ci_high']:.2f}). "
                    "Rely on A&R judgement.", "warn")
        else:
            callout(f"<code>{genre}</code> has too few test songs or hits for a reliable confidence interval. Treat "
                    "these numbers as indicative only.", "warn")
        st.caption("Inside one genre, the genre-informed score mostly re-ranks songs by their *other* genre lists, "
                   "so the audio-only score is the relevant rule here.")

st.header("Validated decision rules")
s10 = sl[sl["capacity"] == 0.10].set_index("strategy")
s5, s20 = sl[sl["capacity"] == 0.05].set_index("strategy"), sl[sl["capacity"] == 0.20].set_index("strategy")
gi, ao = s10.loc["Genre-informed score"], s10.loc["Audio-only score"]
marg_5_10 = (s10.loc["Genre-informed score", "hits_per_1000_candidates"] - s5.loc["Genre-informed score", "hits_per_1000_candidates"]) / 50
marg_10_20 = (s20.loc["Genre-informed score", "hits_per_1000_candidates"] - gi["hits_per_1000_candidates"]) / 100
n_ok = int((wg["lift_ci_low"] > 1).sum())
rules = pd.DataFrame([
    ("R1", "Mixed-genre pool, genre known", "Shortlist top k% by genre-informed score",
     f"10% budget: {gi['hit_rate']:.1%} hits vs {s10.loc['Random selection (baseline)', 'hit_rate']:.1%} random "
     f"(lift {gi['lift']:.2f}, 95% CI {gi['lift_ci_low']:.2f}–{gi['lift_ci_high']:.2f})"),
    ("R2", "Mixed pool, no trusted genre labels", "Shortlist top k% by audio-only score",
     f"10% budget: {ao['hit_rate']:.1%} hits (lift {ao['lift']:.2f}, CI {ao['lift_ci_low']:.2f}–{ao['lift_ci_high']:.2f})"),
    ("R3", "Choosing the budget k", "Add slots while marginal hit rate × value of a hit > cost per slot",
     f"Marginal hit rate {marg_5_10:.1%} (5→10%) and {marg_10_20:.1%} (10→20%). Cost and hit value must come from the label"),
    ("R4", "Single-genre label", "Use audio ranking only where its lift is proven",
     f"Proven in {n_ok} of {len(wg)} genre lists; not proven for pop, rock, hip-hop, dance, edm"),
], columns=["Rule", "Situation", "Decision", "Expected impact (test set)"])
st.markdown("| " + " | ".join(rules.columns) + " |\n|" + "---|" * len(rules.columns) + "\n" +
            "\n".join("| **" + r[0] + "** | " + " | ".join(r[1:]) + " |" for r in rules.itertuples(index=False)))

with st.expander("Genre-by-genre results for rule R4 (20% budget, audio-only score)"):
    st.dataframe(wg.rename(columns={"test_songs": "Test songs", "base_hit_rate": "Random hit rate",
                                    "top20_hit_rate": "Shortlist hit rate", "lift": "Lift",
                                    "lift_ci_low": "CI low", "lift_ci_high": "CI high",
                                    "recommendation": "Recommendation"}).round(2), width="stretch")
    st.caption("61 lists tested at 95% confidence, so about 3 could pass by chance. `singer-songwriter` and "
               "`songwriter` contain the same songs.")

with st.expander("Shortlisted songs at the current settings (genre-informed rule)"):
    top = pool.sort_values("pred_audio_genre", ascending=False).head(n_sel)
    st.dataframe(top[["track_name", "artists", "genres", "pred_audio_genre", "pred_audio", "actual"]]
                 .assign(artists=lambda d: d["artists"].str.replace(";", ", ", regex=False))
                 .rename(columns={"track_name": "Title", "artists": "Artist(s)", "genres": "Genre lists",
                                  "pred_audio_genre": "Genre-informed score", "pred_audio": "Audio-only score",
                                  "actual": "Actual popularity"}).round(1),
                 hide_index=True, width="stretch", height=320)

callout("<b>Assumptions:</b> future candidates resemble these test songs (new artists, same catalogue era); a hit "
        "is one Spotify popularity snapshot; every slot costs the same; \"genre\" means Spotify's genre lists, so the "
        "genre-informed rule is likely optimistic. <b>Not a what-if tool:</b> the models rank existing songs. "
        "They do not show that changing a song's sound would change its popularity.", "warn")
