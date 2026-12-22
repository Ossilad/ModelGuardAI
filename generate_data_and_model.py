"""
ModelGuard AI - Sample Data & Model Generator
==============================================
Creates realistic demo datasets for every monitoring scenario and trains
the baseline model.

    python generate_data_and_model.py

Output
  sample_data/   ← files you can upload in the web app / Streamlit
  data/          ← default files used by `python main.py`
  models/        ← baseline_model.pkl

Scenario files (Loan approval domain, target = approved, sensitive = gender)
  loan_training_data.csv          3 000 rows – reference data the model learned from
  loan_production_stable.csv      1 000 rows – same distribution → should be HEALTHY
  loan_production_drifted.csv     1 000 rows – economy worsens gradually + bank tightens
                                               policy (data drift + concept drift)
  loan_production_biased.csv      1 000 rows – one group has lower income/credit →
                                               unequal approval rates (fairness alert)
  loan_production_unlabeled.csv     800 rows – drifted, but no 'approved' column
                                               (label-free monitoring)
  loan_production_dirty.csv         600 rows – missing values, new categories,
                                               impossible values (data quality)
  loan_production_monthly.csv     1 200 rows – has a 'month' column → use it as the
                                               batch column (Jan … Jun)
  loan_model.pkl                              – trained model you can upload

Second domain (shows ModelGuard works on ANY classification CSV)
  churn_training_data.csv         2 500 rows – telecom churn, target = churn,
                                               sensitive = senior_citizen
  churn_production.csv            1 000 rows – price rise → churn behaviour changes
"""

import os
import shutil
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from utils.helpers import load_config                       # noqa: E402
from utils.model_io import save_model_bundle, train_baseline_model  # noqa: E402

SEED = 42
rng = np.random.default_rng(SEED)

SAMPLE_DIR = os.path.join(ROOT, "sample_data")
DATA_DIR = os.path.join(ROOT, "data")
MODEL_DIR = os.path.join(ROOT, "models")


# ─────────────────────────────────────────────────────────────
#  LOAN APPROVAL DOMAIN
# ─────────────────────────────────────────────────────────────

def _approval_label(credit, income, dti, emp, loan, noise, threshold=0.47):
    """Fair, gender-blind approval policy used to create the true labels."""
    score = ((credit - 300) / 550 * 0.40
             + (np.clip(income, 15000, 200000) - 15000) / 185000 * 0.25
             + (1 - dti) * 0.20
             + np.clip(emp, 0, 30) / 30 * 0.10
             - np.clip(loan / np.maximum(income, 1), 0, 1) * 0.10
             + noise)
    return (score > threshold).astype(int)


def make_loans(n, drift=None, female_gap=0.0, threshold=None, gender_p=(0.50, 0.45, 0.05)):
    """
    drift      : array (0‥1) per row – 0 = training distribution, 1 = fully shifted
    female_gap : reduces income / credit for the 'Female' group (bias scenario)
    threshold  : per-row approval threshold (concept drift = stricter policy)
    """
    d = np.zeros(n) if drift is None else np.asarray(drift, float)
    gender = rng.choice(["Male", "Female", "Non-binary"], n, p=list(gender_p))
    edu_p0 = np.array([0.30, 0.40, 0.22, 0.08])
    edu_p1 = np.array([0.42, 0.36, 0.17, 0.05])
    education = np.array([rng.choice(["High School", "Bachelor", "Master", "PhD"],
                                     p=(edu_p0 * (1 - x) + edu_p1 * x) / 1.0) for x in d])
    edu_bonus = pd.Series(education).map({"High School": 0, "Bachelor": 4000,
                                          "Master": 9000, "PhD": 14000}).to_numpy()

    age = rng.integers(21, 66, n) - (d * rng.integers(0, 8, n)).astype(int)
    age = np.clip(age, 21, 70)
    income = rng.normal(52000 - 14000 * d, 18000 + 2000 * d) + edu_bonus
    credit = rng.normal(675 - 60 * d, 75 + 15 * d)
    loan = rng.normal(15000 + 6000 * d, 7000 + 2000 * d)
    emp = rng.exponential(5.5 - 2.0 * d)
    dti = rng.beta(2 + 1.2 * d, 5 - 1.0 * d)
    accounts = rng.integers(1, 15, n) - (d * 3).astype(int)

    if female_gap:
        f = gender == "Female"
        income[f] -= female_gap * 16000
        credit[f] -= female_gap * 60

    income = np.clip(income, 12000, 220000).round(2)
    credit = np.clip(credit, 300, 850).round(1)
    loan = np.clip(loan, 1000, 60000).round(2)
    emp = np.clip(emp, 0, 35).round(1)
    dti = dti.round(4)
    accounts = np.clip(accounts, 1, 20)

    thr = 0.47 if threshold is None else threshold
    approved = _approval_label(credit, income, dti, emp, loan,
                               rng.normal(0, 0.035, n), thr)
    return pd.DataFrame({
        "age": age, "income": income, "credit_score": credit, "loan_amount": loan,
        "employment_years": emp, "debt_to_income": dti, "num_accounts": accounts,
        "gender": gender, "education": education, "approved": approved,
    })


def make_dirty(base: pd.DataFrame) -> pd.DataFrame:
    df = base.copy()
    n = len(df)
    df["income"] = df["income"].astype(object)
    miss = rng.choice(n, int(0.12 * n), replace=False)
    df.loc[miss, "income"] = np.nan
    miss2 = rng.choice(n, int(0.07 * n), replace=False)
    df.loc[miss2, "employment_years"] = np.nan
    new_edu = rng.choice(n, int(0.10 * n), replace=False)
    df.loc[new_edu, "education"] = "Diploma"                    # unseen category
    new_g = rng.choice(n, int(0.04 * n), replace=False)
    df.loc[new_g, "gender"] = "Prefer not to say"               # unseen category
    bad = rng.choice(n, int(0.08 * n), replace=False)
    df.loc[bad, "credit_score"] = rng.choice([0, 999, 1200], len(bad))  # impossible
    neg = rng.choice(n, int(0.03 * n), replace=False)
    df.loc[neg, "age"] = rng.choice([-1, 150], len(neg))
    df = pd.concat([df, df.sample(int(0.06 * n), random_state=1)], ignore_index=True)
    return df


# ─────────────────────────────────────────────────────────────
#  CUSTOMER CHURN DOMAIN
# ─────────────────────────────────────────────────────────────

def make_churn(n, drift=0.0):
    d = np.full(n, drift, float) if np.isscalar(drift) else np.asarray(drift, float)
    contract = np.array([rng.choice(["Month-to-month", "One year", "Two year"],
                                    p=[0.50 + 0.15 * x, 0.28 - 0.08 * x, 0.22 - 0.07 * x])
                         for x in d])
    internet = np.array([rng.choice(["DSL", "Fiber optic", "No"],
                                    p=[0.38 - 0.13 * x, 0.42 + 0.18 * x, 0.20 - 0.05 * x])
                         for x in d])
    payment = rng.choice(["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
                         n, p=[0.34, 0.22, 0.22, 0.22])
    senior = rng.choice(["Yes", "No"], n, p=[0.17, 0.83])
    tenure = np.clip(rng.exponential(30 - 8 * d), 1, 72).round().astype(int)
    base_charge = pd.Series(internet).map({"DSL": 55, "Fiber optic": 85, "No": 25}).to_numpy()
    monthly = np.clip(rng.normal(base_charge * (1 + 0.18 * d), 12), 18, 130).round(2)
    total = (monthly * tenure * rng.uniform(0.9, 1.05, n)).round(2)
    calls = rng.poisson(1.5 + 1.5 * d)

    logit = (-1.4 + 1.3 * (contract == "Month-to-month") - 0.9 * (contract == "Two year")
             + 0.6 * (internet == "Fiber optic") + 0.35 * (payment == "Electronic check")
             + 0.30 * (senior == "Yes") - 0.035 * tenure + 0.012 * (monthly - 60)
             + 0.28 * calls + 0.9 * d + rng.normal(0, 0.6, n))
    churn = (1 / (1 + np.exp(-logit)) > 0.5).astype(int)
    return pd.DataFrame({
        "customer_tenure_months": tenure, "monthly_charges": monthly, "total_charges": total,
        "contract": contract, "internet_service": internet, "payment_method": payment,
        "senior_citizen": senior, "support_calls": calls, "churn": churn,
    })


# ─────────────────────────────────────────────────────────────
#  MAIN
# ─────────────────────────────────────────────────────────────

def save(df, name, also_data=None):
    path = os.path.join(SAMPLE_DIR, name)
    df.to_csv(path, index=False)
    if also_data:
        shutil.copy(path, os.path.join(DATA_DIR, also_data))
    print(f"   ✅ {name:<34} {df.shape[0]:>5} rows × {df.shape[1]} cols")
    return path


def main():
    for d in (SAMPLE_DIR, DATA_DIR, MODEL_DIR):
        os.makedirs(d, exist_ok=True)

    print("=" * 64)
    print("  ModelGuard AI — Sample Data & Model Generator")
    print("=" * 64)

    print("\n[1/3] Loan approval datasets")
    train = make_loans(3000)
    save(train, "loan_training_data.csv", "training_data.csv")
    print(f"      approval rate (training): {train['approved'].mean():.1%}")

    stable = make_loans(1000)
    save(stable, "loan_production_stable.csv", "stable_batch.csv")

    ramp = np.linspace(0.0, 1.0, 1000) ** 1.3
    drifted = make_loans(1000, drift=ramp, threshold=0.47 + 0.07 * ramp)
    save(drifted, "loan_production_drifted.csv", "production_batch.csv")

    biased = make_loans(1000, female_gap=1.0)
    save(biased, "loan_production_biased.csv", "biased_batch.csv")

    unl = make_loans(800, drift=np.linspace(0.2, 0.9, 800)).drop(columns=["approved"])
    save(unl, "loan_production_unlabeled.csv")

    dirty = make_dirty(make_loans(600, drift=np.full(600, 0.2)))
    save(dirty, "loan_production_dirty.csv")

    months = ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06"]
    monthly = make_loans(1200, drift=np.repeat(np.linspace(0, 0.9, 6), 200),
                         threshold=np.repeat(np.linspace(0.47, 0.52, 6), 200))
    monthly.insert(0, "month", np.repeat(months, 200))
    save(monthly, "loan_production_monthly.csv")

    print("\n[2/3] Customer churn datasets (second domain)")
    save(make_churn(2500), "churn_training_data.csv")
    save(make_churn(1000, drift=np.linspace(0, 1, 1000)), "churn_production.csv")

    print("\n[3/3] Training baseline loan model")
    cfg = load_config()
    bundle = train_baseline_model(train, "approved", "gender", config=cfg)
    bundle.source = "sample"
    m = bundle.baseline_metrics
    print(f"      {bundle.algorithm}: accuracy={m['accuracy']:.3f}  F1={m['f1_score']:.3f}  "
          f"ROC-AUC={m.get('roc_auc', float('nan')):.3f}  (validation split)")
    save_model_bundle(bundle, os.path.join(MODEL_DIR, "baseline_model.pkl"))
    shutil.copy(os.path.join(MODEL_DIR, "baseline_model.pkl"),
                os.path.join(SAMPLE_DIR, "loan_model.pkl"))
    print("   ✅ models/baseline_model.pkl  (+ copy in sample_data/loan_model.pkl)")

    print("\n" + "=" * 64)
    print("  Setup complete! Start the app with one of:")
    print("    python frontend/server.py        → http://localhost:5000")
    print("    streamlit run dashboard/app.py   → http://localhost:8501")
    print("    python main.py --batches 5")
    print("=" * 64)


def ensure_ready(verbose: bool = True) -> None:
    """
    Make sure sample data exists and the sample model was saved with the
    installed scikit-learn version (otherwise rebuild it – takes ~3 s).
    Called automatically by the web app, CLI and Streamlit dashboard.
    """
    import pickle
    import sklearn
    model_p = os.path.join(SAMPLE_DIR, "loan_model.pkl")
    needed = not os.path.exists(os.path.join(SAMPLE_DIR, "loan_training_data.csv")) \
        or not os.path.exists(model_p) \
        or not os.path.exists(os.path.join(MODEL_DIR, "baseline_model.pkl"))
    if not needed:
        try:
            with open(model_p, "rb") as fh:
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    needed = pickle.load(fh).get("sklearn_version") != sklearn.__version__
        except Exception:
            needed = True
    if needed:
        if verbose:
            print("Preparing sample data & model for this Python/scikit-learn version…")
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()) if not verbose else contextlib.nullcontext():
            global rng
            rng = np.random.default_rng(SEED)
            main()


if __name__ == "__main__":
    main()
