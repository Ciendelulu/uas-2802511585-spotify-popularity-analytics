# Spotify Tracks: Can the Sound of a Song Predict Its Popularity?

**Daniel Ferdian Prasetyo** · NIM **2802511585** · Class **LA18**
Enterprise Analytics (ISYS6933003) · UAS Take-Home Project

| | |
|---|---|
| **Dashboard (public)** | **[DASHBOARD URL – add after deploying, see “Deploying the dashboard”]** |
| **Report** | [`report/Report_2802511585_Daniel_Ferdian_Prasetyo.pdf`](report/) |
| **Notebook** | [`notebook/2802511585_analysis.ipynb`](notebook/2802511585_analysis.ipynb) |
| **Pipeline diagram** | [`pipeline/data_pipeline.png`](pipeline/data_pipeline.png) |

## Summary
Record labels choose which songs to sign and promote before those songs have any streams. This project tests how far a song's audio characteristics (danceability, energy, acousticness and so on) can predict its Spotify popularity, how much knowing the genre adds, and how an A&R team should use these predictions to shortlist songs under a limited promotion budget. Using 81,206 de-duplicated songs and models validated on artists they never saw, audio features alone explain about 15% of popularity variation, genre alone about 40%, and audio adds only 2 percentage points once genre is known. Used as a ranking tool, however, the models are valuable: with a 10% promotion budget, a genre-informed shortlist contains 40.1% hits versus 10.9% for random selection (3.7×).

## Key questions
| # | Type | Question |
|---|---|---|
| KQ1 | Descriptive | How is popularity distributed across genres and audio characteristics, and how much do duplicate releases distort the raw data? |
| KQ2 | Predictive | How accurately can popularity be predicted for songs by *new* artists from audio features alone, and how much does genre add? |
| KQ3 | Prescriptive | If an A&R team can promote only a fixed share of candidate songs, which shortlisting rule should it use, and what hit rate can it expect? |

Stakeholder: A&R and release-planning teams at record labels (secondary: independent artists, music marketing teams).

## Dataset
- **Spotify Tracks Dataset** by maharshipandya, 114,000 rows × 21 columns (114 genre lists × 1,000 tracks), collected through the Spotify Web API.
- Source: https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset (mirror: https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)
- **Licence: BSD** (as stated in the dataset card's metadata). The full CSV (20 MB) is included in `data/raw/`; see [`data/README.md`](data/README.md).

## Main findings
| Key question | Quantified finding | Business implication |
|---|---|---|
| KQ1 | Genre explains ~36% of popularity-rank variation (Kruskal–Wallis ε² = 0.36); the best single audio feature explains 3.7%. 14.1% of raw rows show popularity 0 vs 5.8% after merging duplicate releases | Decide the market before fine-tuning the sound; de-duplicate releases before measuring songs |
| KQ2 | Audio only: R² 0.147, MAE 14.3 (baseline 16.2). Genre only: R² 0.399. Audio + genre: R² 0.419. Within one genre: R² 0.027 | Audio-based "hit prediction" is weak; most of its value comes from recognising the genre |
| KQ3 | 10% budget: genre-informed shortlist 40.1% hits (lift 3.69, 95% CI 3.27–4.10); audio only 24.7% (2.27); random 10.9%. Audio ranking is validated in only 10 of 61 single-genre lists | Use model ranking as a first screen on mixed pools; keep human judgement inside mainstream genres |

### Predictive model performance (test set: 17,023 songs by artists not seen in training)
| Model | R² | MAE | RMSE |
|---|---|---|---|
| Baseline (predict training mean) | −0.002 | 16.18 | 19.56 |
| Multiple linear regression | 0.049 | 15.52 | 19.06 |
| **Random Forest (tuned)** | **0.147** | **14.32** | **18.05** |
| HistGradientBoosting | 0.138 | 14.41 | 18.15 |

The train/test split and all cross-validation are **grouped by main artist**. A random split would overstate R² by about 25% (0.176 vs 0.141).

### Prescriptive recommendations (decision rules)
| Rule | Situation | Decision | Expected impact |
|---|---|---|---|
| R1 | Mixed-genre pool, genre known | Shortlist top *k*% by genre-informed score | 10% budget: 40 hits per 1,000 candidates vs 11 at random |
| R2 | No trusted genre labels | Shortlist by audio-only score | 10% budget: 25 hits per 1,000 candidates |
| R3 | Choosing the budget | Add slots while marginal hit rate × value of a hit > cost per slot | Marginal hit rate 27.6% (5→10%), 20.9% (10→20%) |
| R4 | Single-genre label | Use audio ranking only where its lift is proven | Proven in 10 of 61 genre lists; not for pop, rock, hip-hop, dance, edm |

These are ranking rules evaluated on held-out data. They do not claim that changing a song's sound would change its popularity.

## Methodology (five project steps)
1. **Business case and key questions:** stakeholder, decision, and three questions covering all analytics types.
2. **Data pipeline:** source → ingestion → storage → preprocessing → analytics → dashboard ([diagram](pipeline/data_pipeline.png)), with a monthly refresh strategy.
3. **Preprocessing:** 114,000 rows → 81,206 songs. Merges 24,259 repeated track IDs and 8,534 duplicate releases, sets invalid values to missing, and keeps outliers. Every decision is justified in the notebook (decision log, section 3.9).
4. **Analytics:** descriptive (EDA, Spearman, Mann–Whitney, Kruskal–Wallis, VIF, OLS), predictive (baseline, linear regression, Random Forest, gradient boosting; artist-grouped CV; permutation importance; robustness and sensitivity checks) and prescriptive (shortlisting rules with cluster-bootstrap confidence intervals).
5. **Dashboard and recommendations:** Streamlit dashboard with KPIs, filters, 15+ charts and a decision simulator.

## Technologies
Python 3.13 · pandas · NumPy · SciPy · statsmodels · scikit-learn · matplotlib/seaborn (notebook) · Plotly + Streamlit (dashboard) · pytest. Exact versions are in [`requirements.txt`](requirements.txt).

## Repository structure
```
uas-2802511585-spotify-popularity-analytics/
├── README.md
├── report/                 Report_2802511585_Daniel_Ferdian_Prasetyo.pdf (+ .docx), figures/
├── notebook/               2802511585_analysis.ipynb  (Steps 1–5, runs top to bottom)
├── dashboard/              app.py, pages/, components/, assets/, screenshots/
├── data/                   raw/dataset.csv, processed/songs.parquet, README.md
├── pipeline/               data_pipeline.png (+ the script that draws it)
├── presentation/           8-slide deck with speaker notes, Q&A preparation
├── src/                    the notebook's steps as scripts: preprocessing, analysis, modeling, prescriptive, pipeline
├── artifacts/              stored results read by the dashboard (CSV / JSON / Parquet)
├── tests/                  test_parity.py: checks that the results match the notebook
├── scripts/                download_data.py
├── requirements.txt
└── LICENSE                 MIT (code only; the dataset keeps its own licence)
```

## Installation and running
```bash
git clone https://github.com/Ciendelulu/uas-2802511585-spotify-popularity-analytics.git
cd uas-2802511585-spotify-popularity-analytics
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**Notebook:** open `notebook/2802511585_analysis.ipynb` from the `notebook/` folder in Jupyter or VS Code and choose *Restart & Run All*. It uses relative paths (`../data/raw/dataset.csv`), a fixed seed (42), and takes about 20–25 minutes, mostly cross-validation. Or run it headless:
```bash
cd notebook
jupyter nbconvert --to notebook --execute --inplace 2802511585_analysis.ipynb --ExecutePreprocessor.timeout=6000
```

**Dashboard:** from the repository root:
```bash
streamlit run dashboard/app.py
```
The dashboard only reads `artifacts/` and `data/processed/`, which are included, so it starts in seconds.

**Regenerate every result from the raw CSV** (about 20 minutes) and check it against the notebook:
```bash
python -m src.pipeline
python -m pytest tests -q
```

### Deploying the dashboard (Streamlit Community Cloud, free, no login needed for viewers)
1. Push this repository to GitHub as a **public** repository.
2. Go to share.streamlit.io, sign in with GitHub, and click **Create app**.
3. Repository: `Ciendelulu/uas-2802511585-spotify-popularity-analytics`, branch `main`, main file `dashboard/app.py`. Under *Advanced settings*, choose Python 3.13 (3.11 or 3.12 also work).
4. Deploy, then open the URL in a private browser window to confirm it loads without logging in. Paste the URL at the top of this README and on the report cover.

## Limitations
- Popularity is a single Spotify snapshot (about 2022–23) with no release dates.
- The sample has about 1,000 tracks per genre list, so it doesn't represent real listening. Popularity reflects Spotify's own user base.
- "Genre" means Spotify's genre lists, so genre-informed results are likely optimistic.
- Duplicate detection by title + artist is a heuristic.
- Marketing, artist fame and playlist placement aren't in the data, which caps accuracy. No costs or revenues are available, so no ROI is claimed.
- All results are associations, not causal effects.

## AI tool usage disclosure
| Tool | Used for |
|---|---|
| Claude (Anthropic), chat with code execution | Suggesting the dataset; writing and running the analysis code (notebook and `src/`); auditing its own earlier work for errors; building the Streamlit dashboard; drafting the README, report and presentation |

Example prompts (abridged):
1. *"Using this zipped dataset, answer this question: … Predictive Objective … Algorithm Selection … Mathematical and Structural Rationale …"* (forum discussion on algorithm choice)
2. *"Inspect the attached notebook before making any changes. Do not assume that every result or model is correct simply because it exists in the notebook."*
3. *"Compare the existing project against the official requirements, identify every gap, and actually implement the necessary revisions."*

What I decided, changed or verified:
- Chose the music domain and the Spotify dataset (instead of the first suggestion, telecom churn).
- Required an audit of the AI's own earlier results. This led to five documented corrections, e.g. genre statistics recomputed at song level, the genre-only model added, the confidence interval re-estimated by resampling artists, and a sensitivity check of the de-duplication rule.
- Chose not to include a "predict my song" tool, to avoid implying a precision the model doesn't have. The prescriptive step uses validated ranking rules instead.
- **[TO COMPLETE BY STUDENT: describe the checks you did yourself, e.g. re-ran the notebook with Restart & Run All, compared the dashboard numbers with the notebook outputs, read and can explain each cleaning decision.]**

All numbers come from code in this repository and are reproducible. I am responsible for understanding and defending every part of this project.

## Contributor
Daniel Ferdian Prasetyo (2802511585): individual project.
