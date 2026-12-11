"""Draws pipeline/data_pipeline.png. Run from the repository root: python pipeline/make_pipeline_diagram.py

Every box names the actual file / tool used in this repository.
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parent / "data_pipeline.png"
GREEN, INK, MUTED, LINE, FILL, SOFT = "#1B9E57", "#14171C", "#5B6270", "#C9CCC5", "#FFFFFF", "#EAF6EF"

STAGES = [
    ("1  Data source", "Spotify Tracks Dataset\n(Hugging Face / Kaggle,\nBSD licence)\n\n114,000 rows × 21 cols\ncollected via the\nSpotify Web API",
     "dataset.csv"),
    ("2  Ingestion", "scripts/download_data.py\n(HTTP download)\n\npandas.read_csv in\nsrc/data_preprocessing.py",
     "load_raw()"),
    ("3  Storage", "data/raw/dataset.csv\n(immutable raw copy)\n\ndata/processed/\n  songs.parquet\n\nartifacts/\n  *.csv, *.json, *.parquet",
     "file-based, in Git"),
    ("4  Preprocessing", "src/data_preprocessing.py\n(pandas, NumPy)\n\n• drop 1 broken row\n  + 450 exact duplicates\n• merge 24,259 repeated\n  track IDs\n• merge 8,534 duplicate\n  releases of a song\n• invalid tempo / time\n  signature → NaN",
     "81,206 songs"),
    ("5  Analytics", "src/analysis.py\n(SciPy, statsmodels)\nsrc/modeling.py\n(scikit-learn)\nsrc/prescriptive.py\n\n• descriptive statistics\n• Random Forest with\n  artist-grouped CV\n• shortlist decision rules",
     "artifacts/"),
    ("6  Dashboard", "dashboard/app.py\nStreamlit + Plotly\n\nreads artifacts only\n(no retraining)\n\nhosted on Streamlit\nCommunity Cloud",
     "public URL"),
]

fig, ax = plt.subplots(figsize=(18, 7.6), dpi=150)
ax.set_xlim(0, 18); ax.set_ylim(0, 7.6); ax.axis("off")
fig.patch.set_facecolor("#FAFAF8")

ax.text(0.3, 7.15, "Data pipeline: Spotify popularity analytics", fontsize=19, fontweight="bold", color=INK, family="DejaVu Sans")
ax.text(0.3, 6.72, "Run end to end with  python -m src.pipeline  (one command, random seed 42). "
        "notebook/2802511585_analysis.ipynb runs the same steps interactively.",
        fontsize=11, color=MUTED)

w, h, gap, y0 = 2.62, 4.25, 0.33, 1.75
for i, (title, body, out) in enumerate(STAGES):
    x = 0.3 + i * (w + gap)
    hi = i in (3, 4)
    ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=SOFT if hi else FILL, ec=GREEN if hi else LINE, lw=1.8 if hi else 1.2))
    ax.add_patch(FancyBboxPatch((x, y0 + h - 0.62), w, 0.62, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=GREEN if hi else "#3D434D", ec="none"))
    ax.text(x + 0.15, y0 + h - 0.31, title, fontsize=12, fontweight="bold", color="white", va="center")
    ax.text(x + 0.15, y0 + h - 0.85, body, fontsize=8.8, color=INK, va="top", linespacing=1.4)
    ax.text(x + w / 2, y0 + 0.28, out, fontsize=9.5, color=GREEN if hi else MUTED, ha="center",
            fontweight="bold", family="DejaVu Sans Mono")
    if i < len(STAGES) - 1:
        ax.add_patch(FancyArrowPatch((x + w + 0.03, y0 + h / 2), (x + w + gap - 0.03, y0 + h / 2),
                                     arrowstyle="-|>", mutation_scale=18, color=INK, lw=1.6))

ax.add_patch(FancyBboxPatch((0.3, 0.05), 17.4, 1.42, boxstyle="round,pad=0.02,rounding_size=0.1",
                            fc="#FFF6E8", ec="#F5DDB5", lw=1))
ax.text(0.5, 1.2, "Refresh strategy (for an organisation adopting this pipeline)", fontsize=11, fontweight="bold", color=INK)
ax.text(0.5, 0.95,
        "Monthly batch: pull a new snapshot (popularity for known track IDs via the Spotify Web API; audio features from a licensed provider,\n"
        "because Spotify closed its audio-features endpoint to new apps on 27 Nov 2024) → save as a new dated raw file → re-run src.pipeline\n"
        "→ automated checks (tests/) → dashboard reloads the new artifacts. Retrain quarterly, or sooner if test MAE drifts by more than 2 points.",
        fontsize=9.2, color=INK, va="top", linespacing=1.45)

fig.savefig(OUT, bbox_inches="tight", facecolor=fig.get_facecolor())
print("saved", OUT)
