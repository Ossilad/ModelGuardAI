"""
ModelGuard AI — Web Server (Flask)
===================================
    python frontend/server.py          → http://localhost:5000

REST API
  GET    /api/status                    health check + thresholds
  GET    /api/samples                   bundled sample files + one-click scenarios
  GET    /api/sample/<name>             download a sample file
  POST   /api/upload                    upload a CSV or .pkl (multipart field "file")
  POST   /api/run                       run the monitoring pipeline
  GET    /api/history                   list previous runs
  GET    /api/history/<run_id>          full result of a previous run
  DELETE /api/history/<run_id>          delete a run
  GET    /api/report/<run_id>           download the HTML report
  GET    /api/download/<run_id>/alerts  alerts as CSV
  GET    /api/download/<run_id>/scored  production data with predictions as CSV
"""

import io
import json
import os
import re
import sys
import traceback
import uuid
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd                                                   # noqa: E402
from flask import Flask, Response, jsonify, request, send_file, send_from_directory  # noqa: E402

from monitoring.pipeline import MonitoringPipeline, PipelineError     # noqa: E402
from utils.helpers import (APP_VERSION, is_numeric_series, load_config,  # noqa: E402
                           read_csv_safe, resolve_path, setup_logger, to_native)
from utils.history import RunHistory                                   # noqa: E402
from utils.model_io import load_model_bundle                           # noqa: E402
from utils.report import generate_html_report                         # noqa: E402

FRONTEND_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(FRONTEND_DIR, "static")
SAMPLE_DIR = os.path.join(ROOT, "sample_data")

config = load_config()
logger = setup_logger("WebServer", config)
UPLOAD_DIR = resolve_path(config["storage"]["uploads_dir"])
REPORT_DIR = resolve_path(config["storage"]["reports_dir"])
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Only the static/ folder is public – the old version served the whole
# frontend directory, so anyone could download server.py.
app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = int(config["storage"].get("max_upload_mb", 50)) * 1024 * 1024
history = RunHistory(config=config)
pipeline = MonitoringPipeline(config)

ID_RE = re.compile(r"^[a-f0-9]{32}$")
RUN_RE = re.compile(r"^[a-f0-9]{6,32}$")

# ─────────────────────────────────────────────────────────────
#  SAMPLE CATALOGUE
# ─────────────────────────────────────────────────────────────

SAMPLE_FILES = {
    "loan_training_data.csv": "Loan approvals the model was trained on (reference data)",
    "loan_production_stable.csv": "New loan applications – same pattern as training",
    "loan_production_drifted.csv": "Economy slowly worsens + bank tightens policy",
    "loan_production_biased.csv": "One group has lower income/credit → unequal approvals",
    "loan_production_unlabeled.csv": "Drifted data WITHOUT the 'approved' column",
    "loan_production_dirty.csv": "Missing values, new categories, impossible values",
    "loan_production_monthly.csv": "Six months of data with a 'month' column",
    "loan_model.pkl": "Trained Random Forest model for the loan data",
    "churn_training_data.csv": "Telecom customers (target = churn)",
    "churn_production.csv": "Telecom customers after a price increase",
}

SCENARIOS = [
    {"id": "drifted", "title": "Data + concept drift", "emoji": "📉",
     "desc": "The economy worsens month by month and the bank tightens its rules. "
             "Expect drift alerts and falling F1.",
     "train": "loan_training_data.csv", "prod": "loan_production_drifted.csv",
     "model": "loan_model.pkl", "target": "approved", "sensitive": "gender", "batches": 5},
    {"id": "stable", "title": "Healthy model", "emoji": "✅",
     "desc": "Production looks like training. Expect a high health score and no warnings.",
     "train": "loan_training_data.csv", "prod": "loan_production_stable.csv",
     "model": "loan_model.pkl", "target": "approved", "sensitive": "gender", "batches": 5},
    {"id": "biased", "title": "Fairness problem", "emoji": "⚖️",
     "desc": "Female applicants receive far fewer approvals. Expect bias alerts.",
     "train": "loan_training_data.csv", "prod": "loan_production_biased.csv",
     "model": "loan_model.pkl", "target": "approved", "sensitive": "gender", "batches": 5},
    {"id": "dirty", "title": "Bad data quality", "emoji": "🧹",
     "desc": "Missing values, unseen categories and impossible credit scores.",
     "train": "loan_training_data.csv", "prod": "loan_production_dirty.csv",
     "model": "loan_model.pkl", "target": "approved", "sensitive": "gender", "batches": 5},
    {"id": "unlabeled", "title": "No labels yet", "emoji": "🏷️",
     "desc": "Real life: true outcomes arrive late. Monitoring uses drift + prediction shift.",
     "train": "loan_training_data.csv", "prod": "loan_production_unlabeled.csv",
     "model": "loan_model.pkl", "target": "approved", "sensitive": "gender", "batches": 5},
    {"id": "monthly", "title": "Monthly batches", "emoji": "🗓️",
     "desc": "Uses the 'month' column as batches instead of equal splits.",
     "train": "loan_training_data.csv", "prod": "loan_production_monthly.csv",
     "model": "loan_model.pkl", "target": "approved", "sensitive": "gender",
     "batch_col": "month", "batches": 6},
    {"id": "churn", "title": "Different domain (churn)", "emoji": "📞",
     "desc": "Telecom churn data with no model file – ModelGuard auto-trains one.",
     "train": "churn_training_data.csv", "prod": "churn_production.csv",
     "model": None, "target": "churn", "sensitive": "senior_citizen", "batches": 5},
]


# ─────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────

def ok(data, status=200):
    return Response(json.dumps(to_native(data)), status=status, mimetype="application/json")


def fail(message, status=400, trace=None):
    body = {"ok": False, "error": message}
    if trace:
        body["trace"] = trace
    return ok(body, status)


def _upload_path(file_id: str):
    if not ID_RE.match(file_id or ""):
        raise PipelineError("Invalid upload id.")
    meta_p = UPLOAD_DIR / f"{file_id}.json"
    if not meta_p.exists():
        raise PipelineError("Uploaded file not found — please upload it again.")
    meta = json.loads(meta_p.read_text())
    return UPLOAD_DIR / meta["stored"], meta["name"]


def _sample_path(name: str):
    if name not in SAMPLE_FILES:
        raise PipelineError(f"Unknown sample file '{name}'.")
    p = os.path.join(SAMPLE_DIR, name)
    if not os.path.exists(p):
        raise PipelineError("Sample data not found. Run:  python generate_data_and_model.py")
    return p, name


def resolve_source(src):
    """src = {'kind': 'sample'|'upload', 'name'|'id': ...} → (path, display name)"""
    if not src:
        return None, None
    if isinstance(src, str):
        src = {"kind": "sample", "name": src}
    kind = src.get("kind")
    if kind == "sample":
        return _sample_path(src.get("name", ""))
    if kind == "upload":
        return _upload_path(src.get("id", ""))
    if kind in ("auto", "none", None):
        return None, None
    raise PipelineError(f"Unknown data source '{kind}'.")


def describe_csv(df: pd.DataFrame) -> dict:
    sug = MonitoringPipeline.suggest_columns(df)
    cols = []
    for c in df.columns:
        cols.append({"name": c, "dtype": "numeric" if is_numeric_series(df[c]) else "categorical",
                     "unique": int(df[c].nunique()), "missing": int(df[c].isna().sum())})
    batch_like = [c["name"] for c in cols if c["dtype"] == "categorical"
                  and 2 <= c["unique"] <= 24 and re.search(r"month|date|week|batch|period|quarter|day|time",
                                                            c["name"], re.I)]
    return {"rows": int(len(df)), "columns": cols, "suggested": sug, "batch_candidates": batch_like}


# ─────────────────────────────────────────────────────────────
#  PAGES
# ─────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")


@app.route("/favicon.ico")
def favicon():
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><path d="M32 4 8 14v16c0 15 '
           '10 26 24 30 14-4 24-15 24-30V14z" fill="#00ff88"/></svg>')
    return Response(svg, mimetype="image/svg+xml")


# ─────────────────────────────────────────────────────────────
#  API
# ─────────────────────────────────────────────────────────────

@app.route("/api/status")
def status():
    samples_ok = all(os.path.exists(os.path.join(SAMPLE_DIR, n)) for n in SAMPLE_FILES)
    return ok({"ok": True, "ready": samples_ok, "version": APP_VERSION,
               "samples_available": samples_ok,
               "thresholds": config["monitoring"], "health_weights": config["health_score"]})


@app.route("/api/samples")
def samples():
    files = [{"name": n, "desc": d, "kind": "model" if n.endswith(".pkl") else "csv",
              "available": os.path.exists(os.path.join(SAMPLE_DIR, n)),
              "size_kb": round(os.path.getsize(os.path.join(SAMPLE_DIR, n)) / 1024, 1)
              if os.path.exists(os.path.join(SAMPLE_DIR, n)) else 0}
             for n, d in SAMPLE_FILES.items()]
    return ok({"ok": True, "files": files, "scenarios": SCENARIOS})


@app.route("/api/sample/<name>")
def sample_download(name):
    try:
        p, _ = _sample_path(name)
    except PipelineError as e:
        return fail(str(e), 404)
    return send_file(p, as_attachment=True, download_name=name)


@app.route("/api/sample/<name>/inspect")
def sample_inspect(name):
    try:
        p, _ = _sample_path(name)
        if name.endswith(".pkl"):
            b = load_model_bundle(p, "sample")
            return ok({"ok": True, "kind": "model", "model": b.info()})
        return ok({"ok": True, "kind": "csv", **describe_csv(read_csv_safe(p))})
    except Exception as e:
        return fail(str(e))


@app.route("/api/upload", methods=["POST"])
def upload():
    f = request.files.get("file")
    if f is None or not f.filename:
        return fail("No file received.")
    name = os.path.basename(f.filename)
    ext = os.path.splitext(name)[1].lower()
    if ext not in (".csv", ".pkl", ".pickle", ".joblib"):
        return fail("Only .csv data files and .pkl model files are supported.")
    raw = f.read()
    if not raw:
        return fail("The uploaded file is empty.")
    file_id = uuid.uuid4().hex
    try:
        if ext == ".csv":
            info = {"kind": "csv", **describe_csv(read_csv_safe(raw))}
        else:
            if ext == ".joblib":
                import joblib
                obj = joblib.load(io.BytesIO(raw))
                import pickle
                raw = pickle.dumps(obj)
                ext = ".pkl"
            b = load_model_bundle(raw, "uploaded")
            info = {"kind": "model", "model": b.info()}
    except Exception as e:
        return fail(f"Could not read '{name}': {e}")
    stored = f"{file_id}{ext}"
    (UPLOAD_DIR / stored).write_bytes(raw)
    (UPLOAD_DIR / f"{file_id}.json").write_text(json.dumps({"name": name, "stored": stored}))
    return ok({"ok": True, "id": file_id, "name": name, **info})


@app.route("/api/run", methods=["POST"])
def run():
    req = request.get_json(silent=True) or {}
    try:
        train_p, train_name = resolve_source(req.get("train") or "loan_training_data.csv")
        prod_p, prod_name = resolve_source(req.get("prod") or "loan_production_drifted.csv")
        model_src = req.get("model", "loan_model.pkl" if "train" not in req else None)
        model_p, model_name = resolve_source(model_src)
        if not train_p or not prod_p:
            raise PipelineError("Please choose both a training file and a production file.")

        train_df = read_csv_safe(train_p)
        prod_df = read_csv_safe(prod_p)
        bundle = None
        if model_p:
            is_sample = isinstance(model_src, str) or model_src.get("kind") == "sample"
            bundle = load_model_bundle(str(model_p), "sample" if is_sample else "uploaded")

        n_batches = max(1, min(int(req.get("n_batches", 5)), 20))
        result = pipeline.run(
            train_df, prod_df, bundle,
            target_col=req.get("target_col") or None,
            sensitive_feat=req.get("sensitive_feat") or None,
            n_batches=n_batches, batch_col=req.get("batch_col") or None,
            train_name=train_name, prod_name=prod_name,
        )
        data = result.to_dict()
        if model_name:
            data["model"]["file"] = model_name
        history.save(data)
        result.scored_df.to_csv(REPORT_DIR / f"{result.run_id}_scored.csv", index=False)
        return ok(data)
    except PipelineError as e:
        return fail(str(e))
    except ValueError as e:
        return fail(str(e))
    except Exception as e:
        logger.error(traceback.format_exc())
        return fail(f"Unexpected error: {e}", 500, traceback.format_exc())


@app.route("/api/history")
def history_list():
    return ok({"ok": True, "runs": history.list(100)})


@app.route("/api/history/<run_id>", methods=["GET", "DELETE"])
def history_item(run_id):
    if not RUN_RE.match(run_id):
        return fail("Invalid run id.", 404)
    if request.method == "DELETE":
        deleted = history.delete(run_id)
        for suffix in ("_scored.csv", "_report.html"):
            p = REPORT_DIR / f"{run_id}{suffix}"
            if p.exists():
                p.unlink()
        return ok({"ok": deleted})
    data = history.get(run_id)
    return ok(data) if data else fail("Run not found.", 404)


@app.route("/api/report/<run_id>")
def report(run_id):
    if not RUN_RE.match(run_id):
        return fail("Invalid run id.", 404)
    data = history.get(run_id)
    if not data:
        return fail("Run not found.", 404)
    html_doc = generate_html_report(data)
    path = REPORT_DIR / f"{run_id}_report.html"
    path.write_text(html_doc, encoding="utf-8")
    if request.args.get("view"):
        return Response(html_doc, mimetype="text/html")
    return send_file(path, as_attachment=True,
                     download_name=f"ModelGuard_Report_{run_id}.html", mimetype="text/html")


@app.route("/api/download/<run_id>/<kind>")
def download(run_id, kind):
    if not RUN_RE.match(run_id):
        return fail("Invalid run id.", 404)
    if kind == "scored":
        p = REPORT_DIR / f"{run_id}_scored.csv"
        if not p.exists():
            return fail("Scored data is no longer available for this run.", 404)
        return send_file(p, as_attachment=True, download_name=f"scored_predictions_{run_id}.csv")
    if kind == "alerts":
        data = history.get(run_id)
        if not data:
            return fail("Run not found.", 404)
        df = pd.DataFrame(data["alerts"]).drop(columns=["batch", "ts"], errors="ignore")
        buf = io.StringIO()
        df.to_csv(buf, index=False)
        return Response(buf.getvalue(), mimetype="text/csv", headers={
            "Content-Disposition": f"attachment; filename=alerts_{run_id}.csv"})
    return fail("Unknown download type.", 404)


@app.errorhandler(413)
def too_large(_):
    return fail(f"File too large (limit {config['storage'].get('max_upload_mb', 50)} MB).", 413)


@app.errorhandler(404)
def not_found(_):
    if request.path.startswith("/api/"):
        return fail("Not found.", 404)
    return send_from_directory(FRONTEND_DIR, "index.html")


if __name__ == "__main__":
    import generate_data_and_model
    generate_data_and_model.ensure_ready()
    import socket

    def free(p):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sck:
            return sck.connect_ex(("127.0.0.1", p)) != 0

    port = int(os.environ.get("PORT", 5000))
    if not free(port):   # macOS uses port 5000 for AirPlay Receiver
        port = next(p for p in range(port + 1, port + 50) if free(p))
    print("\n" + "═" * 58)
    print(f"  🛡️  ModelGuard AI v{APP_VERSION}  —  http://localhost:{port}")
    print("═" * 58 + "\n")
    app.run(debug=False, host=os.environ.get("HOST", "127.0.0.1"), port=port)
