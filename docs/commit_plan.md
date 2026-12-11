# Commit plan (honest, no back-dating)

The guideline asks for at least five meaningful commits spread over the project period. Your local repository currently has one commit ("Initial commit", the old folder layout). Commits made from now on will carry today's date, which is fine. **Do not change commit dates**: lecturers can see through it, and it would undermine the AI disclosure.

Copy the revised files into your local repository **in stages**. Each stage below is a real, reviewable step. In GitHub Desktop: copy the files, check the *Changes* tab, write the summary, click *Commit to main*.

| # | Copy / change | Commit summary |
|---|---|---|
| 2 | Delete the old `notebooks/` and `docs/screenshots/`; add `requirements.txt`, `.gitignore`, `.gitattributes`, `LICENSE`, `data/README.md`, `scripts/` | `Restructure repo to UAS convention; pin requirements` |
| 3 | `pipeline/` (diagram + script) | `Add data pipeline diagram with refresh strategy` |
| 4 | `src/prescriptive.py`, updated `src/pipeline.py`, `artifacts/prescriptive_*.csv`, `tests/` | `Add prescriptive analytics: shortlist decision rules` |
| 5 | `notebook/2802511585_analysis.ipynb`, `report/figures/` | `Restructure notebook into Steps 1-5 with decision log and prescriptive section` |
| 6 | `dashboard/` (decision simulator, recommendations, screenshots) | `Add decision simulator and key questions to dashboard` |
| 7 | `report/` (docx + pdf) | `Add project report` |
| 8 | `presentation/`, `README.md`, `docs/` | `Add presentation, README and AI disclosure` |

Then **Publish repository** with the name `uas-2802511585-spotify-popularity-analytics` (Public, so the lecturer and Streamlit Cloud can see it).

Later commits that happen naturally:
- After deploying: `Add public dashboard link` (README, report cover, slide 7).
- After filling in your own verification notes: `Complete AI disclosure`.
- Any fix after rehearsing or reviewing.

Keep each commit focused on one change, and write the summary as what the commit does.
