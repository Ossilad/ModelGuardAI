"""
ModelGuard AI - Monitoring Pipeline
====================================
The single engine used by the CLI (main.py), the web app
(frontend/server.py) and the Streamlit dashboard (dashboard/app.py).

    training CSV ─┐
    production CSV┼─► validate ─► (load or auto-train model) ─► data quality
    model .pkl  ──┘        │
                           ▼
          split production data into batches (time windows)
                           │  for each batch
                           ├─► predict
                           ├─► drift (features + predictions)
                           ├─► performance (if labels present)
                           ├─► bias / fairness
                           └─► alerts
                           ▼
            health score + recommendations ─► MonitoringResult
"""

import uuid
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from monitoring.alert_system import AlertLevel, AlertManager
from monitoring.bias_detection import BiasDetector, make_group_labels
from monitoring.data_quality import DataQualityChecker
from monitoring.drift_detection import DriftDetector
from monitoring.performance_monitor import PerformanceMonitor
from utils.helpers import (APP_VERSION, is_numeric_series, load_config,
                           setup_logger, split_into_batches, timestamp_now,
                           to_native)
from utils.model_io import ModelBundle, train_baseline_model

logger = setup_logger("Pipeline")


class PipelineError(ValueError):
    """Raised for user-fixable input problems (shown as a friendly message)."""


@dataclass
class MonitoringResult:
    run_id: str
    created_at: str
    meta: dict
    model_info: dict
    data_quality: object
    drift_reports: list
    perf_metrics: list
    bias_reports: list
    alert_manager: AlertManager
    drift_detector: DriftDetector
    perf_monitor: PerformanceMonitor
    bias_detector: BiasDetector
    health: dict
    recommendations: list
    degradation: dict
    train_df: pd.DataFrame = None
    prod_df: pd.DataFrame = None
    scored_df: pd.DataFrame = None
    extras: dict = field(default_factory=dict)

    # ── summary used by every UI ────────────────────────────────
    @property
    def summary(self) -> dict:
        counts = self.alert_manager.get_alert_counts()
        last_perf = self.perf_metrics[-1] if self.perf_metrics else None
        return {
            "n_batches": len(self.drift_reports),
            "n_drift_alerts": int(sum(r.drift_detected for r in self.drift_reports)),
            "n_bias_alerts": int(sum(r.bias_detected for r in self.bias_reports)),
            "n_perf_alerts": int(sum(m.any_alert for m in self.perf_metrics)),
            "last_accuracy": round(last_perf.accuracy, 4) if last_perf else None,
            "last_f1": round(last_perf.f1_score, 4) if last_perf else None,
            "total_alerts": len(self.alert_manager.alerts),
            "critical_alerts": counts.get("CRITICAL", 0),
            "warning_alerts": counts.get("WARNING", 0),
            "info_alerts": counts.get("INFO", 0),
            "health_score": self.health["score"],
            "health_status": self.health["status"],
            "has_labels": bool(self.perf_metrics),
        }

    def to_dict(self, include_distributions: bool = True) -> dict:
        d = {
            "ok": True,
            "run_id": self.run_id,
            "created_at": self.created_at,
            "version": APP_VERSION,
            "meta": self.meta,
            "model": self.model_info,
            "summary": self.summary,
            "health": self.health,
            "recommendations": self.recommendations,
            "degradation": self.degradation,
            "data_quality": self.data_quality.to_dict(),
            "drift": [r.to_dict() for r in self.drift_reports],
            "perf": [m.to_dict() for m in self.perf_metrics],
            "bias": [r.to_dict() for r in self.bias_reports],
            "alerts": [a.to_dict() for a in self.alert_manager.get_all_alerts()],
            "thresholds": self.extras.get("thresholds", {}),
        }
        if include_distributions:
            d["distributions"] = self.extras.get("distributions", {})
            d["data_preview"] = self.extras.get("data_preview", {})
        return to_native(d)


# ─────────────────────────────────────────────────────────────
#  PIPELINE
# ─────────────────────────────────────────────────────────────

class MonitoringPipeline:
    def __init__(self, config: dict = None):
        self.config = config or load_config()

    # ── helpers ─────────────────────────────────────────────────
    @staticmethod
    def suggest_columns(df: pd.DataFrame) -> dict:
        """Guess the target and sensitive columns of an uploaded CSV."""
        cols = list(df.columns)
        lower = {c.lower(): c for c in cols}
        target = None
        for name in ["approved", "target", "label", "y", "class", "outcome", "churn",
                     "default", "fraud", "attrition", "survived", "readmitted", "hired"]:
            if name in lower:
                target = lower[name]
                break
        if target is None:
            binary = [c for c in cols if df[c].nunique(dropna=True) == 2]
            target = binary[-1] if binary else cols[-1]
        sensitive = None
        for name in ["gender", "sex", "race", "ethnicity", "age_group", "age", "region",
                     "religion", "marital_status", "senior_citizen", "nationality"]:
            if name in lower and lower[name] != target:
                sensitive = lower[name]
                break
        if sensitive is None:
            cats = [c for c in cols if c != target and not is_numeric_series(df[c])
                    and 2 <= df[c].nunique() <= 10]
            sensitive = cats[0] if cats else None
        return {"target": target, "sensitive": sensitive}

    def _validate(self, train_df, prod_df, target_col, sensitive_feat):
        if train_df is None or train_df.empty:
            raise PipelineError("Training (reference) data is empty.")
        if prod_df is None or prod_df.empty:
            raise PipelineError("Production data is empty.")
        if target_col not in train_df.columns:
            raise PipelineError(f"Target column '{target_col}' is not in the training data. "
                                f"Available: {', '.join(train_df.columns)}")
        shared = [c for c in train_df.columns if c in prod_df.columns and c != target_col]
        if len(shared) < 1:
            raise PipelineError("Training and production data have no feature columns in "
                                "common — did you upload the right files?")
        if sensitive_feat and sensitive_feat not in prod_df.columns:
            raise PipelineError(f"Sensitive column '{sensitive_feat}' is not in the "
                                f"production data.")
        if sensitive_feat and sensitive_feat == target_col:
            raise PipelineError("The sensitive column cannot be the same as the target.")
        if len(prod_df) < 20:
            raise PipelineError("Production data needs at least 20 rows to monitor.")

    def _health(self, dq, drift_reports, perf, bias_reports) -> dict:
        w = self.config.get("health_score", {}).get("weights", {})
        pcfg = self.config["monitoring"]["performance"]
        bthr = self.config["monitoring"]["bias"]["demographic_parity_threshold"]
        comps = {}

        per_batch = []
        for r in drift_reports:
            s = 1.0 - min(1.0, r.pct_features_drifted / 100 / 0.6)
            if r.prediction_drift and r.prediction_drift.get("drift"):
                s -= 0.2
            per_batch.append(max(0.0, s))
        comps["drift"] = float(np.mean(per_batch)) if per_batch else None

        if perf:
            vals = [min(1.0, m.accuracy / pcfg["min_accuracy"], m.f1_score / pcfg["min_f1_score"])
                    for m in perf]
            comps["performance"] = float(np.clip((np.mean(vals) - 0.5) / 0.5, 0, 1))
        else:
            comps["performance"] = None

        bvals = []
        for b in bias_reports:
            if b.insufficient_data:
                continue
            if not b.bias_detected:
                bvals.append(1.0)
            else:
                bvals.append(float(np.clip(0.7 - (b.demographic_parity_difference - bthr) / (3 * bthr),
                                           0, 0.7)))
        comps["bias"] = float(np.mean(bvals)) if bvals else None
        comps["data_quality"] = float(dq.quality_score)

        total_w = sum(w.get(k, 0) for k, v in comps.items() if v is not None)
        score = sum(w.get(k, 0) * v for k, v in comps.items() if v is not None) / (total_w or 1)
        score = round(100 * score, 1)
        status = "Healthy" if score >= 80 else ("Needs Attention" if score >= 60 else "Critical")
        return {"score": score, "status": status,
                "components": {k: (None if v is None else round(100 * v, 1))
                               for k, v in comps.items()},
                "weights": w}

    def _recommendations(self, dq, drift_reports, perf, bias_reports, bundle, has_labels):
        recs = []
        n = len(drift_reports)
        drifted_batches = [r for r in drift_reports if r.drift_detected]
        if drifted_batches:
            feats = pd.Series([f for r in drifted_batches for f in r.drifted_features])
            top = ", ".join(feats.value_counts().index[:4])
            recs.append({"priority": "high" if len(drifted_batches) > n / 2 else "medium",
                         "title": "Retrain the model on recent data",
                         "detail": f"Dataset drift in {len(drifted_batches)}/{n} batches. "
                                   f"Most affected features: {top}."})
        if perf and any(m.any_alert for m in perf):
            worst = min(perf, key=lambda m: m.f1_score)
            recs.append({"priority": "high",
                         "title": "Investigate the drop in model quality",
                         "detail": f"Lowest F1 was {worst.f1_score:.3f} in batch {worst.batch_id} "
                                   f"(accuracy {worst.accuracy:.3f})."})
        biased = [b for b in bias_reports if b.bias_detected]
        if biased:
            b = biased[-1]
            recs.append({"priority": "high" if len(biased) > n / 2 else "medium",
                         "title": f"Run a fairness review on '{b.sensitive_feature}'",
                         "detail": f"Bias flagged in {len(biased)}/{n} batches; "
                                   f"'{b.disfavored_group}' is approved least often."})
        if dq.issues:
            recs.append({"priority": "medium", "title": "Fix data quality problems at the source",
                         "detail": dq.issues[0]})
        if not has_labels:
            recs.append({"priority": "low", "title": "Collect ground-truth labels",
                         "detail": "Production data has no target column, so accuracy cannot be "
                                   "measured. Prediction-drift is used as an early warning."})
        if bundle.source == "auto-trained":
            recs.append({"priority": "low", "title": "Upload your real model for exact results",
                         "detail": "A baseline model was auto-trained on the training data "
                                   "because no .pkl model was provided."})
        if not recs or all(r["priority"] == "low" for r in recs):
            recs.insert(0, {"priority": "ok", "title": "Model is healthy",
                            "detail": "No significant drift, performance or fairness problems."})
        return recs

    # ── main entry point ────────────────────────────────────────
    def run(self, train_df: pd.DataFrame, prod_df: pd.DataFrame,
            bundle: ModelBundle = None, target_col: str = None,
            sensitive_feat: str = None, n_batches: int = None,
            batch_col: str = None, train_name: str = "training data",
            prod_name: str = "production data", progress=None) -> MonitoringResult:
        cfg = self.config
        n_batches = int(n_batches or cfg.get("pipeline", {}).get("default_batches", 5))
        if bundle is not None and not target_col:
            target_col = bundle.target_col
        target_col = target_col or self.suggest_columns(train_df)["target"]
        if sensitive_feat in ("", "none", "None"):
            sensitive_feat = None
        if batch_col in ("", "none", "None"):
            batch_col = None

        self._validate(train_df, prod_df, target_col, sensitive_feat)
        notices = []
        step = (lambda p, msg: progress(p, msg)) if progress else (lambda p, msg: None)

        # 1 ── model ─────────────────────────────────────────────
        step(5, "Preparing model…")
        if bundle is None:
            bundle = train_baseline_model(train_df, target_col, sensitive_feat,
                                          exclude_cols=[batch_col] if batch_col else None,
                                          config=cfg)
            notices.append(f"No model uploaded — auto-trained a {bundle.algorithm} baseline "
                           f"(validation accuracy {bundle.baseline_metrics['accuracy']:.3f}).")
        if not bundle.feature_cols:
            bundle.feature_cols = [c for c in train_df.columns
                                   if c not in (target_col, batch_col)]
        bundle.target_col = bundle.target_col or target_col
        missing = [c for c in bundle.feature_cols if c not in prod_df.columns]
        if missing:
            raise PipelineError(f"The model needs columns that are missing in production data: "
                                f"{', '.join(missing)}")
        missing_tr = [c for c in bundle.feature_cols if c not in train_df.columns]
        if missing_tr:
            raise PipelineError(f"The model needs columns missing in training data: "
                                f"{', '.join(missing_tr)}")

        pre = bundle.preprocessor.fit(train_df)      # fits only columns without encoders
        bundle.encoders, bundle.medians = pre.encoders, pre.medians
        for w in bundle.warnings:
            notices.append(w)

        # sanity check: can the model predict on the training data?
        try:
            X_train = pre.transform(train_df)
            ref_pred, ref_scores = bundle.predict(X_train)
        except Exception as exc:
            raise PipelineError(f"The model could not make predictions on the training data "
                                f"({exc}). Is this the right model for this dataset?") from exc

        has_labels = target_col in prod_df.columns and prod_df[target_col].notna().any()

        # 2 ── monitors ──────────────────────────────────────────
        drift_cols = [c for c in train_df.columns if c in prod_df.columns
                      and c not in (target_col, batch_col)]
        dq = DataQualityChecker(train_df[drift_cols], cfg).check(
            prod_df[[c for c in prod_df.columns if c not in (target_col, batch_col)]])
        drift_det = DriftDetector(train_df[drift_cols], cfg, reference_predictions=ref_pred)
        perf_mon = PerformanceMonitor(bundle.model, cfg, baseline=bundle.baseline_metrics)
        bias_det = BiasDetector(bundle.model, sensitive_feat or "—", cfg)
        alerts = AlertManager(cfg)
        alerts.evaluate_data_quality(dq)
        for msg in notices:
            alerts.add_system_alert(msg)

        # 3 ── batches ───────────────────────────────────────────
        if batch_col and batch_col in prod_df.columns:
            order = list(dict.fromkeys(prod_df[batch_col].tolist()))
            batches = [prod_df[prod_df[batch_col] == v].reset_index(drop=True) for v in order]
            batch_labels = [str(v) for v in order]
        else:
            batches = split_into_batches(prod_df, n_batches)
            batch_labels = [f"Batch {i}" for i in range(1, len(batches) + 1)]

        drift_reports, perf_metrics, bias_reports, scored = [], [], [], []
        for i, b in enumerate(batches, start=1):
            step(10 + int(80 * i / len(batches)), f"Analysing batch {i}/{len(batches)}…")
            X = pre.transform(b)
            y_pred, y_score = bundle.predict(X)

            dr = drift_det.detect(b[drift_cols], batch_id=i, current_predictions=y_pred)
            drift_reports.append(dr)
            alerts.evaluate_drift(dr, batch_id=i)

            y_true = None
            if has_labels and target_col in b.columns:
                y_true = bundle.encode_target(b[target_col])
                if (y_true >= 0).sum() >= 5:
                    pm = perf_mon.evaluate_predictions(y_true, y_pred, y_score, batch_id=i)
                    perf_metrics.append(pm)
                    alerts.evaluate_performance(pm, batch_id=i)
                else:
                    y_true = None

            if sensitive_feat:
                groups = make_group_labels(b[sensitive_feat], train_df.get(sensitive_feat))
                br = bias_det.analyze_predictions(groups, y_pred, y_true, batch_id=i)
                bias_reports.append(br)
                alerts.evaluate_bias(br, batch_id=i)

            out = b.copy()
            out.insert(0, "mg_batch", batch_labels[i - 1])
            classes = bundle.target_classes
            out["mg_prediction"] = [classes[int(p)] if classes and 0 <= int(p) < len(classes)
                                    else p for p in y_pred]
            if y_score is not None:
                out["mg_score"] = np.round(y_score, 4)
            scored.append(out)

        step(95, "Scoring health…")
        health = self._health(dq, drift_reports, perf_metrics, bias_reports)
        if alerts.get_critical_alerts() and health["score"] >= 80:
            health["score"], health["status"] = 79.0, "Needs Attention"
        recs = self._recommendations(dq, drift_reports, perf_metrics, bias_reports,
                                     bundle, bool(perf_metrics))

        result = MonitoringResult(
            run_id=uuid.uuid4().hex[:10], created_at=timestamp_now(),
            meta={
                "train_name": train_name, "prod_name": prod_name,
                "train_rows": int(len(train_df)), "prod_rows": int(len(prod_df)),
                "n_features": len(drift_cols), "target_col": target_col,
                "sensitive_feat": sensitive_feat, "n_batches": len(batches),
                "batch_col": batch_col, "batch_labels": batch_labels,
                "batch_sizes": [int(len(b)) for b in batches],
                "has_labels": bool(perf_metrics), "notices": notices,
            },
            model_info=bundle.info(), data_quality=dq,
            drift_reports=drift_reports, perf_metrics=perf_metrics, bias_reports=bias_reports,
            alert_manager=alerts, drift_detector=drift_det, perf_monitor=perf_mon,
            bias_detector=bias_det, health=health, recommendations=recs,
            degradation=perf_mon.get_degradation_summary(),
            train_df=train_df, prod_df=prod_df, scored_df=pd.concat(scored, ignore_index=True),
        )
        result.extras["thresholds"] = {
            "drift": cfg["monitoring"]["drift"], "performance": cfg["monitoring"]["performance"],
            "bias": cfg["monitoring"]["bias"], "data_quality": cfg["monitoring"]["data_quality"],
        }
        result.extras["distributions"] = self._distributions(train_df, prod_df, drift_cols)
        result.extras["data_preview"] = self._preview(train_df, prod_df)
        logger.info(f"Run {result.run_id} finished: health={health['score']} "
                    f"alerts={len(alerts.alerts)}")
        step(100, "Done")
        return result

    @staticmethod
    def _distributions(train_df, prod_df, cols, max_points: int = 1500) -> dict:
        rng = np.random.default_rng(0)
        out = {}
        for c in cols:
            if is_numeric_series(train_df[c]):
                tr = pd.to_numeric(train_df[c], errors="coerce").dropna().to_numpy()
                pr = pd.to_numeric(prod_df[c], errors="coerce").dropna().to_numpy()
                if len(tr) > max_points:
                    tr = rng.choice(tr, max_points, replace=False)
                if len(pr) > max_points:
                    pr = rng.choice(pr, max_points, replace=False)
                out[c] = {"type": "numerical", "train": np.round(tr, 4).tolist(),
                          "prod": np.round(pr, 4).tolist()}
            else:
                tr = train_df[c].astype(str).value_counts(normalize=True)
                pr = prod_df[c].astype(str).value_counts(normalize=True)
                cats = list(dict.fromkeys(list(tr.index) + list(pr.index)))[:20]
                out[c] = {"type": "categorical", "categories": cats,
                          "train": [round(float(tr.get(k, 0)), 4) for k in cats],
                          "prod": [round(float(pr.get(k, 0)), 4) for k in cats]}
        return out

    @staticmethod
    def _preview(train_df, prod_df) -> dict:
        def block(df):
            head = df.head(10).astype(object).where(df.head(10).notna(), None)
            desc = df.describe(include="all").T.reset_index().rename(columns={"index": "column"})
            desc = desc.astype(object).where(desc.notna(), None)
            return {"columns": list(df.columns), "rows": head.values.tolist(),
                    "shape": [int(df.shape[0]), int(df.shape[1])],
                    "missing": int(df.isna().sum().sum()),
                    "describe": {"columns": list(desc.columns), "rows": desc.values.tolist()}}
        numeric = train_df[[c for c in train_df.columns if is_numeric_series(train_df[c])]]
        corr = numeric.corr().round(3) if numeric.shape[1] > 1 else pd.DataFrame()
        return {"train": block(train_df), "prod": block(prod_df),
                "correlation": {"columns": list(corr.columns),
                                "values": corr.fillna(0).values.tolist()}}
