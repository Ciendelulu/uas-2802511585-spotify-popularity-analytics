import pandas as pd
import streamlit as st

from components import data as D
from components.ui import callout, page_header, stat_card

m = D.metrics()
page_header("Decisions", "Recommendations",
            "Each key question with its quantified answer and what it means for A&R and release-planning teams.")
if not D.has_models():
    st.info(D.SETUP_HINT)
    st.stop()
sl, wg = D.table("prescriptive_shortlist", index=False), D.table("prescriptive_within_genre")
if not D.require(sl, wg):
    st.stop()

dq, lad, rf, base = m["data_quality"], m["ladder"], m["test"]["Random Forest (tuned)"], m["test"]["Baseline"]
rob, k = m["robust"]["r2_within_genre"], m["kruskal"]["song_level"]["epsilon_squared"]
s10 = sl[sl["capacity"] == 0.10].set_index("strategy")
gi, ao, rnd = s10.loc["Genre-informed score"], s10.loc["Audio-only score"], s10.loc["Random selection (baseline)"]
n_ok = int((wg["lift_ci_low"] > 1).sum())

st.header("Key question → finding → implication")
stat_card("KQ1 · Descriptive: how is popularity distributed, and how much do duplicates distort it?", [
    ("Finding", f"Genre explains about <b>{k:.0%}</b> of popularity-rank variation (ε² = {k:.2f}); the best single "
                f"audio feature explains 3.7%. {dq['zero_share_raw']:.1%} of raw rows show popularity 0 vs "
                f"{dq['zero_share_songs']:.1%} after merging duplicate releases "
                f"({dq['zero_share_multi_version']:.0%} zeros among multi-version songs)."),
    ("Implication", "Plan the market and genre before fine-tuning the sound, and de-duplicate releases before "
                    "measuring or promoting a song."),
], chip=("descriptive", "gray"))
stat_card("KQ2 · Predictive: how well can popularity be predicted for new artists, and what does genre add?", [
    ("Finding", f"Audio only: R² <b>{rf['R2']:.3f}</b>, MAE {rf['MAE']:.1f} (baseline {base['MAE']:.1f}). Genre only: "
                f"R² {lad['Genre only']['R2']:.3f}. Audio + genre: R² {lad['Audio + genre']['R2']:.3f}. Within one genre, "
                f"audio explains R² {rob:.3f}."),
    ("Implication", "Audio-based hit prediction is weak, and most of its value comes from recognising the genre. "
                    "Don't treat an audio score as a forecast of a song's exact popularity."),
], chip=("predictive", "gray"))
stat_card("KQ3 · Prescriptive: with a limited promotion budget, which shortlisting rule should be used?", [
    ("Finding", f"With a 10% budget, ranking by the genre-informed model gives <b>{gi['hit_rate']:.1%}</b> hits vs "
                f"{rnd['hit_rate']:.1%} for random selection (lift {gi['lift']:.2f}, 95% CI {gi['lift_ci_low']:.2f}–"
                f"{gi['lift_ci_high']:.2f}); audio only gives {ao['hit_rate']:.1%} ({ao['lift']:.2f}×). Inside single "
                f"genres, audio ranking is validated in only {n_ok} of {len(wg)} lists."),
    ("Implication", "Use model ranking as a first screen on mixed candidate pools; inside mainstream genres keep "
                    "human A&R judgement. Try budgets on the Decision simulator page."),
], chip=("prescriptive", "green"))

st.header("Recommendations")
recs = [
    ("Screen mixed candidate pools with the genre-informed ranking (R1)",
     f"Expected {gi['hits_per_1000_candidates']:.0f} hits per 1,000 candidates at a 10% budget, vs "
     f"{rnd['hits_per_1000_candidates']:.0f} by random choice. Use it as a first screen, then apply A&R judgement.",
     "Decision simulator; test set of unseen artists."),
    ("Size the promotion budget by marginal hit rate (R3)",
     "Each extra slot between a 10% and 20% budget still finds hits at about twice the random rate, but with "
     "diminishing returns. Add slots only while the value of the extra hits covers the cost per slot.",
     "Marginal hit rate 20.9% (10→20%) vs 10.9% random."),
    ("Decide the market before the sound",
     "Where a song competes explains far more of its Spotify popularity than how it sounds.",
     f"Genre-only R² {lad['Genre only']['R2']:.2f} vs audio-only {lad['Audio only']['R2']:.2f}; ε² = {k:.2f}."),
    ("Give genre-specific sound advice, not a universal formula",
     "\"Louder\" or \"more danceable\" helps in some genres and hurts in others. Benchmark a song against successful "
     "songs in its own genre.",
     "Within-genre correlations change sign for every audio feature."),
    ("Keep human judgement inside mainstream genres (R4)",
     "Audio ranking is not reliably better than random for pop, rock, hip-hop, dance or edm.",
     f"Validated in {n_ok} of {len(wg)} genre lists (95% cluster-bootstrap CI above 1)."),
    ("Consolidate duplicate releases",
     "Copies of a song on singles, albums and compilations are rated separately, and the extra copies sit near zero.",
     f"{dq['zero_share_multi_version']:.0%} zero rate for multi-version songs vs {dq['zero_share_single_version']:.0%}."),
]
for i, (title, body, ev) in enumerate(recs, 1):
    stat_card(f"{i} · {title}", [("What to do", body), ("Evidence", ev)])

st.header("What this analysis does not show")
callout("""
<ul style="margin:0 0 0 1.1rem; padding:0">
<li><b>Causation.</b> All results are associations. The models rank existing songs; they don't show that changing a song's sound would change its popularity.</li>
<li><b>Money.</b> Costs and revenues aren't in the data, so no ROI is claimed. Rule R3 needs the label's own cost per slot and value of a hit.</li>
<li><b>Representative market behaviour.</b> The sample has about 1,000 tracks per genre list, popularity is one Spotify snapshot (c. 2022–23), and "genre" means Spotify's genre lists, so genre-informed results are likely optimistic.</li>
</ul>""", "warn")
