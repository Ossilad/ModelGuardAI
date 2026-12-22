# ModelGuard AI — What was fixed and added in v2.0

## 🐞 Bugs fixed

| # | Problem in the old version | Fix |
|---|---|---|
| 1 | **Bias detection never worked in the CLI** (`main.py`). It swapped the encoded `gender` column for text, the model then refused to predict, the error was swallowed and every batch reported "no bias" (DPD = 0). | Predictions are now made once by the pipeline and passed to the bias detector, which no longer calls the model itself. |
| 2 | Bias alerts showed the internal name `'_group_label_'` instead of `gender`. | The real column name is used everywhere. |
| 3 | **False bias alarms**: the "Non-binary" group had only ~5 rows per batch, giving random 40 % gaps. | Groups below `min_group_size` are excluded, and a chi-square significance test is required before raising a bias alert. |
| 4 | **False drift alarms on clean data**: one feature with p < 0.05 out of 9 flagged the whole batch (multiple-testing problem). | Dataset drift now needs ≥ 30 % of features drifted; single-feature drift is an INFO note. |
| 5 | Categorical columns (gender, education) were tested with the KS test on label codes (0,1,2) – statistically wrong. | Categorical columns use the Chi-square test; numeric use KS; both report PSI. |
| 6 | Unseen categories were silently replaced by the first category (e.g. a new city became "Bangalore"). | Unseen / missing categories get code −1 and are reported in Data Quality. |
| 7 | Uploaded model without encoders: training and production were label-encoded **separately**, so the same word got different numbers → fake drift. | One `Preprocessor` is fitted on training data and reused. |
| 8 | Missing numeric values crashed the model. | Filled with the training median and reported. |
| 9 | Model `.pkl` from a different scikit-learn version broke or warned. | Clear message; sample model auto-rebuilds for the installed version; auto-train fallback. |
| 10 | Flask server exposed the whole `frontend/` folder (anyone could download `server.py`). | Only `frontend/static/` is public; upload/run ids are validated (no path traversal). |
| 11 | The HTML page had **no upload** – it could only run the built-in sample. | Full upload of training CSV, production CSV and model. |
| 12 | Thresholds in the HTML page were hard-coded and could disagree with `config.yaml`. | Read live from the server. |
| 13 | Three copies of the pipeline (CLI, Flask, Streamlit) with different bugs. | One shared `monitoring/pipeline.py`. |
| 14 | Config/log paths broke when started from another folder. | All paths resolved from the project root; missing config keys fall back to defaults. |
| 15 | `datetime.utcnow()` deprecated; `use_container_width` deprecated in Streamlit. | Replaced with current APIs. |
| 16 | `0.0` accuracy displayed as "—" (`if last_acc:` bug). | Explicit `is None` checks. |
| 17 | Shipped a broken macOS `.venv`, `.idea`, `__MACOSX` and a junk folder literally named `{data,models,…}`. | Removed; clean `requirements.txt`. |
| 18 | Prediction drift compared against the model's over-confident scores on its own training data → false alarms. | Compares share of predicted classes instead. |
| 19 | PSI exploded (> 1.0) when a bin was empty. | Laplace smoothing. |
| 20 | Port 5000 clashes with AirPlay on macOS. | Picks the next free port automatically. |

## ✨ New features

* **Auto-train**: monitor any classification CSV without a model file.
* **Data Quality module** (missing, unseen categories, out-of-range, duplicates, schema).
* **PSI** drift magnitude + severity levels; **prediction drift** for unlabeled data.
* **ROC-AUC**, baseline comparison (validation score saved with the model) and trend.
* **Disparate impact (80 % rule)** and proper **equalized odds** (TPR and FPR).
* Numeric sensitive attributes (e.g. age) are binned into ranges automatically.
* **Model Health Score (0–100)** + plain-English **recommendations**.
* **Batch by date column** (e.g. month) instead of equal splits.
* **Run history** stored in SQLite with a health-over-time chart.
* **Downloadable HTML report** (print to PDF), alerts CSV, predictions CSV.
* **7 one-click demo scenarios** incl. a second domain (telecom churn).
* New web UI: upload, column pickers, heat-map, distributions, confusion matrix, timeline, help page, mobile layout, works offline (Chart.js bundled).
* CLI scenarios, `--report`, `--json`; Streamlit dashboard rebuilt on the shared engine.
* **26 automated tests** (`pytest -q`), REST API, Dockerfile, run scripts.
