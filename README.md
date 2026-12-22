# 🛡️ ModelGuard AI
### ML Model Monitoring & Observability Platform — v2.0

ModelGuard AI watches a machine-learning model **after** it has been deployed.
It compares the data the model was **trained** on with the data it sees in
**production** and tells you – in plain English – when the model can no longer
be trusted:

| Check | Question it answers | Method |
|---|---|---|
| 🧹 **Data quality** | Is the incoming data broken? | missing values, unseen categories, out-of-range values, duplicates, schema |
| 📡 **Data drift** | Has the data changed? | KS test (numeric), Chi-square (categorical), PSI (size of change) |
| 🎯 **Prediction drift** | Is the model suddenly deciding differently? (works without labels) | Chi-square on predicted-class shares |
| 📊 **Performance** | Is the model still accurate? | Accuracy, Precision, Recall, F1, ROC-AUC, baseline drop, trend |
| ⚖️ **Fairness** | Does it treat groups unfairly? | Demographic parity, disparate impact (80 % rule), equalized odds + significance test |
| 🚨 **Alerts & health** | What should I do? | tiered alerts, 0–100 health score, recommendations, HTML report |

---

## 1. Quick start (3 commands)

```bash
# 1. create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 2. install
pip install -r requirements.txt

# 3. run the web app (sample data + model are created automatically)
python frontend/server.py
```
Open the address printed in the terminal (normally **http://localhost:5000**;
on macOS port 5000 is used by AirPlay, so it automatically picks 5001).

Or simply run `./run.sh` (macOS / Linux) or `run.bat` (Windows).

### Other ways to run
```bash
streamlit run dashboard/app.py                 # Streamlit dashboard → http://localhost:8501
python main.py                                 # terminal report (drift scenario)
python main.py --scenario biased               # stable | drifted | biased | dirty | unlabeled | monthly | churn
python main.py --train my_train.csv --batch my_prod.csv --target label --sensitive gender --report report.html
pytest -q                                      # 26 automated tests
```

---

## 2. Using your own data

You need two CSV files (and optionally a model):

| File | Required | Notes |
|---|---|---|
| **Training data** | ✅ | The data the model learned from. Must contain the target column. |
| **Production data** | ✅ | New data the model is scoring. Same feature columns. Target column optional (if missing → label-free monitoring). |
| **Model (.pkl)** | optional | A pickled scikit-learn classifier. If you skip it, ModelGuard **auto-trains** a Random Forest baseline. |

In the web app: **New Analysis → ② Or use your own data** → drop the files →
choose the *target* and *sensitive* columns → **Run Analysis**.

The model file can be
* a ModelGuard bundle (created by `generate_data_and_model.py`),
* the old v1 bundle format (`{"model", "encoders", "feature_cols"}`), or
* any plain fitted scikit-learn estimator/Pipeline that accepts the numeric-encoded columns.

> ⚠️ Only upload `.pkl` files you trust – Python pickles can run code when opened.

---

## 3. Sample data (in `sample_data/`)

| File | Scenario | Expected result |
|---|---|---|
| `loan_training_data.csv` | 3 000 loan applications (reference) | – |
| `loan_production_stable.csv` | same pattern as training | ✅ Healthy (~98) |
| `loan_production_drifted.csv` | economy worsens + bank tightens policy over time | 📉 drift grows each batch, F1 falls |
| `loan_production_biased.csv` | female applicants have lower income/credit | ⚖️ bias alert in every batch |
| `loan_production_unlabeled.csv` | drifted, **no `approved` column** | 🏷️ prediction-drift warnings, no accuracy |
| `loan_production_dirty.csv` | missing values, "Diploma", credit score 999 | 🧹 data-quality alert |
| `loan_production_monthly.csv` | has a `month` column | 🗓️ one batch per month |
| `loan_model.pkl` | trained Random Forest | upload as the model |
| `churn_training_data.csv` / `churn_production.csv` | telecom churn (target `churn`, sensitive `senior_citizen`) | shows it works on **any** dataset |

Re-create them any time with `python generate_data_and_model.py`.

---

## 4. Project structure

```
ModelGuardAI/
├── config/config.yaml            ← every threshold (no code changes needed)
├── monitoring/
│   ├── pipeline.py               ← ★ the single engine used by all 3 interfaces
│   ├── data_quality.py           ← schema / missing / unseen / range checks
│   ├── drift_detection.py        ← KS, Chi-square, PSI, prediction drift
│   ├── performance_monitor.py    ← accuracy … ROC-AUC, baseline drop, trend
│   ├── bias_detection.py         ← DPD, disparate impact, equalized odds, significance
│   └── alert_system.py           ← CRITICAL / WARNING / INFO alerts + advice
├── utils/
│   ├── helpers.py                ← config, logging, safe CSV reading
│   ├── model_io.py               ← preprocessing, model loading, auto-training
│   ├── history.py                ← SQLite run history
│   └── report.py                 ← downloadable HTML report
├── frontend/                     ← main web app (Flask REST API + HTML/JS/CSS)
│   ├── server.py
│   ├── index.html
│   └── static/ (css, js, vendor/chart.js – works offline)
├── dashboard/app.py              ← Streamlit dashboard (alternative UI)
├── main.py                       ← command-line interface
├── generate_data_and_model.py    ← creates sample data + trains the sample model
├── tests/test_modelguard.py      ← pytest suite
├── sample_data/  data/  models/  ← generated files
└── storage/  reports/  logs/     ← created at runtime
```

### How a run works
```
training CSV ─┐
production CSV┼─► validate ─► load / auto-train model ─► data-quality check
model .pkl ───┘                              │
                     split production data into batches (equal size or by a date column)
                                             │  for every batch
                                             ├─► predict
                                             ├─► feature drift + prediction drift
                                             ├─► performance (if labels exist)
                                             ├─► fairness (if a sensitive column is chosen)
                                             └─► alerts
                                             ▼
                  health score + recommendations ─► saved to history ─► UI / report / CSV
```

---

## 5. Key formulas

* **KS statistic** – largest gap between the two cumulative distributions (0 = identical, 1 = completely different).
* **PSI** = Σ (cur% − ref%) · ln(cur% / ref%) over 10 quantile bins (Laplace-smoothed). < 0.1 small · 0.1–0.25 moderate · ≥ 0.25 large.
* **Dataset drift** = share of drifted features ≥ 30 %.
* **DPD** = max(P(ŷ=1 | group)) − min(P(ŷ=1 | group)).
* **Disparate impact** = min rate ÷ max rate (< 0.8 fails the "80 % rule").
* **Equalized odds gap** = max gap in TPR or FPR between groups.
* **Health score** = 30 % drift + 40 % performance + 20 % fairness + 10 % data quality
  (weights re-normalised when a part cannot be measured). ≥ 80 Healthy · 60–79 Needs Attention · < 60 Critical.

---

## 6. REST API (for integration)

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/status` | health check + thresholds |
| GET | `/api/samples` | sample files + scenarios |
| POST | `/api/upload` | upload CSV / .pkl (multipart `file`) |
| POST | `/api/run` | run monitoring (JSON body) |
| GET | `/api/history` · `/api/history/<id>` | previous runs |
| GET | `/api/report/<id>` | HTML report |
| GET | `/api/download/<id>/alerts` · `/scored` | CSV exports |

Example:
```bash
curl -X POST localhost:5000/api/run -H "Content-Type: application/json" \
     -d '{"train":"loan_training_data.csv","prod":"loan_production_biased.csv","model":"loan_model.pkl","target_col":"approved","sensitive_feat":"gender"}'
```

---

## 7. Deployment
* **Local network:** `HOST=0.0.0.0 python frontend/server.py`
* **Docker:** `docker build -t modelguard . && docker run -p 5000:5000 modelguard`
* **Streamlit Community Cloud:** push to GitHub → share.streamlit.io → entry point `dashboard/app.py`.

## 8. Troubleshooting
| Problem | Fix |
|---|---|
| `Address already in use` | another app uses the port – ModelGuard picks the next free one automatically, or set `PORT=5055`. |
| "saved with a different scikit-learn version" | harmless warning; the sample model is rebuilt automatically. For your own model, re-save it with your current scikit-learn. |
| "columns missing in production data" | the production CSV must contain every feature column the model was trained on. |
| Charts don't show | the page loads Chart.js from `frontend/static/vendor/` – make sure that folder was copied. |
