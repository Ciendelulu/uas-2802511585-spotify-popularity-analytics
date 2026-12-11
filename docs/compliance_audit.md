# Compliance audit: UAS Take-Home Project (Enterprise Analytics, ISYS6933003)

**Basis of the audit.** The official guideline PDF was not available when this audit was done. The requirements below come from the detailed summary in the student's request, which quotes the guideline (rubric weights, folder convention, report format, slide limit, prescriptive methods). Anything that only the PDF could confirm is marked **UNVERIFIED**. Re-check this table against the PDF before submission.

Status key: FULLY SATISFIED · PARTIALLY SATISFIED · NOT SATISFIED · UNVERIFIED. "Before" means the project state on 7 Dec 2026; "After" means this revision.

| No. | Requirement | Before | After | Evidence / file | Remaining action |
|---|---|---|---|---|---|
| 1 | Real, public dataset with source URL and licence | PARTIAL (in notebook only) | FULLY SATISFIED | `README.md`, `data/README.md`: Hugging Face URL and Kaggle mirror; licence BSD per the dataset card | – |
| 2 | Case registration | UNVERIFIED | UNVERIFIED | Outside the repository | Confirm the case is registered under "Music / Spotify" |
| 3 | Business problem and stakeholder defined | PARTIAL | FULLY SATISFIED | Notebook Step 1 (1.1–1.3); report §1 | – |
| 4 | At least one descriptive, one predictive and one prescriptive key question | NOT SATISFIED (no prescriptive question) | FULLY SATISFIED | KQ1–KQ3: notebook 1.4, README, report Table 1, dashboard overview | – |
| 5 | Each insight as key question → quantified finding → business implication | PARTIAL | FULLY SATISFIED | Notebook end of 4A/4B/4C and 5.2; report Table 10; dashboard Recommendations | – |
| 6 | Notebook follows the five project steps | PARTIAL (organised as "Phases") | FULLY SATISFIED* | `notebook/2802511585_analysis.ipynb`, Steps 1–5 | *Step names assumed (business case, pipeline, preprocessing, analytics, dashboard); check against the PDF |
| 7 | Pipeline diagram (source, ingestion, storage, preprocessing, analytics, dashboard) with real tools and refresh strategy, saved as `pipeline/data_pipeline.png` | NOT SATISFIED | FULLY SATISFIED | `pipeline/data_pipeline.png` (+ `make_pipeline_diagram.py`); notebook Step 2; report §3 | – |
| 8 | Every preprocessing decision justified (problem, handling, why, consequence) + before/after table | PARTIAL (justified but scattered, no summary table) | FULLY SATISFIED | Notebook 3.1–3.9: decision log with 11 decisions; before/after table cell; report Tables 3–4 | – |
| 9 | Descriptive analytics: summary statistics, segment comparisons, charts, quantified findings | FULLY SATISFIED | FULLY SATISFIED | Notebook 4A (7 charts, 5 tests); report §5 | – |
| 10 | Predictive: target, features, appropriate split, baseline, stronger model, metrics, comparison, interpretation, leakage, reproducibility | FULLY SATISFIED | FULLY SATISFIED | Notebook 4B (artist-grouped split, grouped CV, 4 models, permutation importance, robustness and sensitivity checks); `tests/test_parity.py` | – |
| 11 | Prescriptive: recommendation from predictive results using optimisation, scenario or decision rules, with quantified impact and assumptions | **NOT SATISFIED** (only general advice) | FULLY SATISFIED | Notebook 4C, `src/prescriptive.py`: 4 decision rules evaluated on the held-out test set, 3 budget scenarios, 3 hit thresholds, cluster-bootstrap CIs, assumptions and limits; dashboard Decision simulator; report §7 | – |
| 12 | Dashboard: answers key questions, KPI cards, ≥3 charts, ≥1 interactive filter, prediction/recommendation view | PARTIAL (no recommendation view) | FULLY SATISFIED | `dashboard/`: 8 pages, 20+ charts, filters, Decision simulator; all pages tested headlessly with no exceptions | – |
| 13 | Dashboard publicly accessible without login | NOT SATISFIED | **NOT SATISFIED** | Not deployed: needs the student's GitHub and Streamlit accounts | Deploy (README → "Deploying the dashboard"), test in a private window, add the URL to README, report cover and slide 7 |
| 14 | Repository named `uas-<NIM>-<short-case-name>` with the required folders | NOT SATISFIED | FULLY SATISFIED (locally) | `uas-2802511585-spotify-popularity-analytics/` with `report/`, `notebook/`, `dashboard/screenshots/`, `data/raw`, `data/processed`, `pipeline/`, `requirements.txt` | Publish under this name (the existing local repo has the old name) |
| 15 | README: name/NIM/class, case summary, dataset URL + licence, key questions, dashboard link, notebook instructions, AI disclosure | NOT SATISFIED (no README) | PARTIAL | `README.md` covers all items | Add the dashboard URL; complete the AI-disclosure line marked TO COMPLETE |
| 16 | `requirements.txt` lists every library with version | PARTIAL (minimum versions, one unused library) | FULLY SATISFIED | Exact pins for the 13 libraries actually imported or needed to run notebook and tests | – |
| 17 | Notebook runs top to bottom without errors (Restart & Run All), relative paths, fixed seeds | PARTIAL (path pointed to a file next to the notebook) | FULLY SATISFIED | Executed from a clean kernel on 11 Dec 2026: 45 code cells, 0 errors; reads `../data/raw/dataset.csv`; `RNG = 42`; checked by `tests/test_parity.py` | – |
| 18 | Notebook at `notebook/<NIM>_analysis.ipynb` | NOT SATISFIED | FULLY SATISFIED | `notebook/2802511585_analysis.ipynb` | – |
| 19 | Report: 12–20 pages excl. cover/references/appendix; Times New Roman 12; 1.5 spacing; APA 7; numbered and referenced figures and tables; required sections; cover with title, name, NIM, class, course, repo and dashboard links | NOT SATISFIED (no report) | PARTIAL | `report/Report_2802511585_Daniel_Ferdian_Prasetyo.pdf/.docx`: 16 body pages, 11 figures and 11 tables (APA style), 10 references | Add the dashboard URL on the cover; complete the AI-disclosure line. Note: table cells and captions use single spacing for readability; body text is 1.5 (check the PDF allows this) |
| 20 | Presentation ≤10 minutes, ≤8 slides, live dashboard demo | NOT SATISFIED (15-slide plan) | FULLY SATISFIED | `presentation/2802511585_final_presentation.pptx`: 8 slides, timed speaker notes (Bahasa Indonesia), demo slide; `QA_preparation.md` | Rehearse with a timer |
| 21 | AI disclosure in README and report appendix (tools, uses, 2–3 example prompts, what the student changed or verified) | NOT SATISFIED | PARTIAL | README "AI tool usage disclosure"; report Appendix | The student must write what they personally verified |
| 22 | ≥5 meaningful commits distributed over the project period | NOT SATISFIED (1 local commit) | **NOT SATISFIED** | – | Follow `docs/commit_plan.md`. Past dates cannot be honestly recreated |
| 23 | Submission checklist items | UNVERIFIED | UNVERIFIED | PDF not provided | Tick the PDF's checklist against this table |

## Risk by rubric component
| Component (weight) | Risk now | Why |
|---|---|---|
| Business case & key questions (10%) | Low | Three typed key questions, stakeholder and decision stated |
| Data pipeline design (10%) | Low | Diagram matches the code; refresh strategy included |
| Data preprocessing (15%) | Low | 11 justified decisions, before/after table, sensitivity check |
| Descriptive analytics (10%) | Low | Quantified, effect-size based |
| Predictive analytics (15%) | Low–medium | Method is sound; the modest R² must be defended well (see Q&A) |
| Prescriptive analytics (10%) | Medium | Newly added. Rule-based and honest, but no optimisation with real costs (the data has none) |
| Dashboard (15%) | **High until deployed** | Public, login-free access is unmet until the student deploys |
| Report & repository quality (5%) | Medium | Commit-history requirement unmet; placeholders to fill |
| Presentation & questions (10%) | Medium | Depends on rehearsal; the lecturer may ask about any notebook cell |

This is a self-assessment against the quoted requirements, **not** an estimate of an official grade.
