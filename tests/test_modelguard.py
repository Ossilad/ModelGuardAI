"""
ModelGuard AI — automated tests
    pytest -q
Covers each monitoring module, the end-to-end pipeline on every sample
scenario, model loading/training, and the web API.
"""

import io
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "frontend"))

import generate_data_and_model                                    # noqa: E402
from monitoring.bias_detection import BiasDetector, make_group_labels  # noqa: E402
from monitoring.data_quality import DataQualityChecker            # noqa: E402
from monitoring.drift_detection import DriftDetector, psi_numeric  # noqa: E402
from monitoring.performance_monitor import PerformanceMonitor     # noqa: E402
from monitoring.pipeline import MonitoringPipeline, PipelineError  # noqa: E402
from utils.helpers import load_config, read_csv_safe, split_into_batches  # noqa: E402
from utils.model_io import (Preprocessor, load_model_bundle,      # noqa: E402
                            save_model_bundle, train_baseline_model)
from utils.report import generate_html_report                     # noqa: E402

SD = os.path.join(ROOT, "sample_data")


@pytest.fixture(scope="session", autouse=True)
def samples():
    generate_data_and_model.ensure_ready(verbose=False)


@pytest.fixture(scope="session")
def cfg():
    return load_config()


@pytest.fixture(scope="session")
def train():
    return read_csv_safe(os.path.join(SD, "loan_training_data.csv"))


@pytest.fixture(scope="session")
def bundle():
    return load_model_bundle(os.path.join(SD, "loan_model.pkl"), "sample")


def run(train, prod_file, bundle=None, target="approved", sens="gender", **kw):
    prod = read_csv_safe(os.path.join(SD, prod_file))
    return MonitoringPipeline().run(train, prod, bundle, target, sens, kw.pop("n", 5), **kw)


# ── unit: statistics ─────────────────────────────────────────
def test_psi_zero_for_identical_and_large_for_shift():
    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 5000)
    assert psi_numeric(a, a) < 0.01
    assert psi_numeric(a, rng.normal(1.5, 1, 5000)) > 0.25


def test_drift_detector_numeric_and_categorical(cfg):
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"x": rng.normal(0, 1, 2000), "c": rng.choice(list("AB"), 2000, p=[.5, .5])})
    same = pd.DataFrame({"x": rng.normal(0, 1, 500), "c": rng.choice(list("AB"), 500, p=[.5, .5])})
    shifted = pd.DataFrame({"x": rng.normal(2, 1, 500), "c": rng.choice(list("AB"), 500, p=[.9, .1])})
    det = DriftDetector(ref, cfg)
    assert not det.detect(same, 1).drift_detected
    r = det.detect(shifted, 2)
    assert r.drift_detected and set(r.drifted_features) == {"x", "c"}
    tests = {f.feature_name: f.test_name for f in r.feature_results}
    assert tests == {"x": "KS", "c": "Chi-square"}


def test_bias_detector_flags_real_gap_but_not_noise(cfg):
    det = BiasDetector(None, "g", cfg)
    groups = np.array(["A"] * 200 + ["B"] * 200)
    fair = np.r_[np.ones(100), np.zeros(100), np.ones(96), np.zeros(104)]
    biased = np.r_[np.ones(150), np.zeros(50), np.ones(40), np.zeros(160)]
    assert not det.analyze_predictions(groups, fair).bias_detected
    rep = det.analyze_predictions(groups, biased)
    assert rep.bias_detected and rep.disfavored_group == "B"
    assert rep.demographic_parity_difference == pytest.approx(0.55)
    assert rep.demographic_parity_ratio == pytest.approx(0.2667, abs=1e-3)


def test_bias_small_groups_excluded(cfg):
    det = BiasDetector(None, "g", cfg)
    groups = np.array(["A"] * 100 + ["B"] * 100 + ["C"] * 5)
    preds = np.r_[np.ones(50), np.zeros(50), np.ones(50), np.zeros(50), np.ones(5)]
    rep = det.analyze_predictions(groups, preds)
    assert rep.excluded_groups == ["C"] and not rep.bias_detected


def test_numeric_sensitive_is_binned(train):
    labels = make_group_labels(train["age"], train["age"])
    assert 3 <= labels.nunique() <= 4


def test_performance_monitor_alerts(cfg):
    pm = PerformanceMonitor(None, cfg, baseline={"accuracy": .9, "f1_score": .9})
    y = np.array([1, 0] * 50)
    good = pm.evaluate_predictions(y, y, None, 1)
    assert good.accuracy == 1 and not good.any_alert
    bad = pm.evaluate_predictions(y, 1 - y, None, 2)
    assert bad.accuracy == 0 and bad.accuracy_alert and bad.drop_alert


def test_data_quality_detects_problems(train, cfg):
    dirty = read_csv_safe(os.path.join(SD, "loan_production_dirty.csv"))
    rep = DataQualityChecker(train.drop(columns=["approved"]), cfg).check(dirty.drop(columns=["approved"]))
    text = " ".join(rep.issues)
    assert "missing" in text and "Diploma" in text and "outside the training range" in text
    clean = DataQualityChecker(train.drop(columns=["approved"]), cfg).check(train.drop(columns=["approved"]))
    assert clean.quality_score == 1.0 and not clean.issues


def test_split_into_batches_handles_edge_cases():
    df = pd.DataFrame({"a": range(10)})
    assert [len(b) for b in split_into_batches(df, 3)] == [4, 3, 3]
    assert len(split_into_batches(df, 50)) == 10


# ── model I/O ────────────────────────────────────────────────
def test_preprocessor_handles_unseen_and_missing():
    df = pd.DataFrame({"n": [1.0, 2.0, 3.0], "c": ["a", "b", "a"]})
    pre = Preprocessor(["n", "c"]).fit(df)
    out = pre.transform(pd.DataFrame({"n": [None, 5.0], "c": ["z", None]}))
    assert out["n"].tolist() == [2.0, 5.0] and out["c"].tolist() == [-1, -1]


def test_auto_train_and_round_trip(tmp_path, train, cfg):
    b = train_baseline_model(train, "approved", "gender", config=cfg)
    assert b.baseline_metrics["accuracy"] > 0.75 and b.target_classes == ["0", "1"]
    p = tmp_path / "m.pkl"
    save_model_bundle(b, p)
    b2 = load_model_bundle(str(p))
    assert b2.feature_cols == b.feature_cols and b2.encoders == b.encoders


def test_load_plain_sklearn_model(train):
    from sklearn.tree import DecisionTreeClassifier
    import pickle
    X = train[["age", "income", "credit_score"]]
    m = DecisionTreeClassifier(max_depth=3).fit(X, train["approved"])
    b = load_model_bundle(pickle.dumps(m))
    assert b.feature_cols == ["age", "income", "credit_score"]


def test_bad_pickle_gives_friendly_error():
    with pytest.raises(ValueError, match="auto-train"):
        load_model_bundle(b"not a pickle")


def test_semicolon_csv():
    df = read_csv_safe(b"a;b;c\n1;2;x\n3;4;y\n")
    assert list(df.columns) == ["a", "b", "c"]


# ── end-to-end scenarios ─────────────────────────────────────
def test_stable_is_healthy(train, bundle):
    r = run(train, "loan_production_stable.csv", bundle)
    assert r.health["status"] == "Healthy"
    assert r.alert_manager.get_alert_counts()["CRITICAL"] == 0
    assert sum(d.drift_detected for d in r.drift_reports) == 0


def test_drifted_detects_drift_and_degradation(train, bundle):
    r = run(train, "loan_production_drifted.csv", bundle)
    assert r.drift_reports[-1].drift_detected and r.drift_reports[-1].severity == "high"
    assert r.perf_metrics[-1].f1_score < 0.6
    assert r.degradation["trend"] == "degrading"
    assert r.health["status"] != "Healthy"


def test_biased_detects_bias_against_female(train, bundle):
    r = run(train, "loan_production_biased.csv", bundle)
    assert all(b.bias_detected for b in r.bias_reports)
    assert {b.disfavored_group for b in r.bias_reports} == {"Female"}


def test_unlabeled_uses_prediction_drift(train, bundle):
    r = run(train, "loan_production_unlabeled.csv", bundle)
    assert r.perf_metrics == [] and r.health["components"]["performance"] is None
    assert any(d.prediction_drift["drift"] for d in r.drift_reports)


def test_monthly_batch_column(train, bundle):
    r = run(train, "loan_production_monthly.csv", bundle, batch_col="month")
    assert r.meta["batch_labels"] == ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06"]


def test_churn_auto_trained():
    tr = read_csv_safe(os.path.join(SD, "churn_training_data.csv"))
    r = run(tr, "churn_production.csv", None, "churn", "senior_citizen")
    assert r.model_info["source"] == "auto-trained" and r.drift_reports[-1].drift_detected


def test_result_is_json_and_report_renders(train, bundle):
    d = run(train, "loan_production_dirty.csv", bundle).to_dict()
    json.dumps(d)
    html = generate_html_report(d)
    assert "<html" in html and "Data quality" in html


@pytest.mark.parametrize("target,sens,msg", [
    ("nope", "gender", "not in the training data"),
    ("approved", "approved", "cannot be the same"),
    ("approved", "missing_col", "not in the production data"),
])
def test_validation_errors(train, target, sens, msg):
    prod = read_csv_safe(os.path.join(SD, "loan_production_stable.csv"))
    with pytest.raises(PipelineError, match=msg):
        MonitoringPipeline().run(train, prod, None, target, sens)


# ── web API ──────────────────────────────────────────────────
@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import server
    server.history = server.RunHistory(str(tmp_path_factory.mktemp("h") / "h.db"))
    return server.app.test_client()


def test_api_scenario_run_and_history(client):
    r = client.post("/api/run", json={"train": "loan_training_data.csv", "prod": "loan_production_biased.csv",
                                      "model": "loan_model.pkl", "target_col": "approved",
                                      "sensitive_feat": "gender"})
    d = r.get_json()
    assert r.status_code == 200 and d["ok"] and d["summary"]["n_bias_alerts"] == 5
    rid = d["run_id"]
    assert client.get(f"/api/history/{rid}").get_json()["run_id"] == rid
    assert client.get(f"/api/report/{rid}").status_code == 200
    assert b"mg_prediction" in client.get(f"/api/download/{rid}/scored").data
    assert client.delete(f"/api/history/{rid}").get_json()["ok"]


def test_api_upload_and_run(client):
    def up(name):
        with open(os.path.join(SD, name), "rb") as fh:
            return client.post("/api/upload", data={"file": (io.BytesIO(fh.read()), name)},
                               content_type="multipart/form-data").get_json()
    t, p = up("churn_training_data.csv"), up("churn_production.csv")
    assert t["ok"] and t["suggested"]["target"] == "churn"
    d = client.post("/api/run", json={"train": {"kind": "upload", "id": t["id"]},
                                      "prod": {"kind": "upload", "id": p["id"]},
                                      "target_col": "churn", "sensitive_feat": "senior_citizen"}).get_json()
    assert d["ok"] and d["model"]["source"] == "auto-trained"


def test_api_rejects_bad_input(client):
    assert client.post("/api/run", json={"train": "../config/config.yaml"}).status_code == 400
    assert client.post("/api/run", json={"train": {"kind": "upload", "id": "../../x"}}).status_code == 400
    assert client.get("/api/history/..%2F..").status_code == 404
    r = client.post("/api/upload", data={"file": (io.BytesIO(b"x"), "a.exe")}, content_type="multipart/form-data")
    assert r.status_code == 400
