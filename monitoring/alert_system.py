"""
ModelGuard AI - Alert System Module
=====================================
Turns monitoring results into prioritised alerts:

  🔴 CRITICAL – act now (e.g. most features drifted, accuracy far below limit)
  🟡 WARNING  – investigate soon
  🟢 INFO     – worth knowing, no action needed

Every alert also carries a short, plain-English recommendation.
"""

from dataclasses import dataclass
from enum import Enum

import pandas as pd

from utils.helpers import load_config, setup_logger, timestamp_now

logger = setup_logger("AlertSystem")


class AlertLevel(str, Enum):
    CRITICAL = "CRITICAL"
    WARNING = "WARNING"
    INFO = "INFO"


class AlertType(str, Enum):
    DRIFT = "Data Drift"
    PREDICTION_DRIFT = "Prediction Drift"
    PERFORMANCE = "Performance Degradation"
    BIAS = "Bias Detected"
    DATA_QUALITY = "Data Quality"
    SYSTEM = "System"


LEVEL_ORDER = {AlertLevel.CRITICAL: 0, AlertLevel.WARNING: 1, AlertLevel.INFO: 2}


@dataclass
class Alert:
    alert_id: int
    batch_id: int
    timestamp: str
    level: AlertLevel
    alert_type: AlertType
    title: str
    message: str
    metric_name: str = ""
    metric_value: float = None
    threshold: float = None
    recommendation: str = ""

    @property
    def emoji(self) -> str:
        return {"CRITICAL": "🔴", "WARNING": "🟡", "INFO": "🟢"}.get(self.level.value, "⚪")

    def to_dict(self) -> dict:
        return {
            "id": self.alert_id, "batch": self.batch_id, "batch_id": self.batch_id,
            "ts": self.timestamp, "timestamp": self.timestamp,
            "level": self.level.value, "type": self.alert_type.value,
            "title": self.title, "message": self.message, "metric": self.metric_name,
            "value": round(float(self.metric_value), 4) if self.metric_value is not None else None,
            "threshold": float(self.threshold) if self.threshold is not None else None,
            "recommendation": self.recommendation,
        }


class AlertManager:
    def __init__(self, config: dict = None):
        self.config = config or load_config()
        self.enabled = self.config.get("alerts", {}).get("enabled", True)
        self.alerts: list = []
        self._counter = 0

    def _create_alert(self, batch_id, level, alert_type, title, message,
                      metric_name="", metric_value=None, threshold=None,
                      recommendation="") -> Alert:
        self._counter += 1
        alert = Alert(alert_id=self._counter, batch_id=batch_id, timestamp=timestamp_now(),
                      level=level, alert_type=alert_type, title=title, message=message,
                      metric_name=metric_name,
                      metric_value=None if metric_value is None else float(metric_value),
                      threshold=threshold, recommendation=recommendation)
        if self.enabled:
            self.alerts.append(alert)
            # monitoring findings are data events, not application errors → INFO in the log file
            logger.info(f"[{level.value}] {title}: {message}")
        return alert

    # ── drift ───────────────────────────────────────────────────
    def evaluate_drift(self, drift_report, batch_id: int) -> list:
        cfg = self.config.get("monitoring", {}).get("drift", {})
        share_thr = cfg.get("drift_share_threshold", 0.30)
        new = []
        dr = drift_report
        top = sorted([f for f in dr.feature_results if f.drift_detected],
                     key=lambda f: f.psi, reverse=True)
        names = ", ".join(f"{f.feature_name} (PSI {f.psi:.2f})" for f in top[:4])
        if dr.drift_detected:
            level = AlertLevel.CRITICAL if dr.severity == "high" else AlertLevel.WARNING
            new.append(self._create_alert(
                batch_id, level, AlertType.DRIFT, "Dataset Drift Detected",
                f"{len(dr.drifted_features)} of {dr.total_features_tested} features "
                f"({dr.pct_features_drifted:.0f}%) changed significantly versus training "
                f"data (limit {share_thr:.0%}). Biggest shifts: {names}.",
                "pct_features_drifted", dr.pct_features_drifted / 100, share_thr,
                "The incoming data no longer looks like the training data. Check the "
                "data pipeline for errors; if the change is real, retrain the model on "
                "recent data."))
        elif dr.drifted_features:
            new.append(self._create_alert(
                batch_id, AlertLevel.INFO, AlertType.DRIFT, "Minor Feature Drift",
                f"{len(dr.drifted_features)} feature(s) shifted slightly: {names}. "
                f"Below the dataset-drift limit, so no action required yet.",
                "pct_features_drifted", dr.pct_features_drifted / 100, share_thr,
                "Keep watching these features over the next batches."))

        pdrift = dr.prediction_drift
        if pdrift and pdrift.get("drift"):
            new.append(self._create_alert(
                batch_id, AlertLevel.WARNING, AlertType.PREDICTION_DRIFT,
                "Model Decisions Have Shifted",
                f"Share of positive predictions moved from "
                f"{pdrift['reference_positive_rate']:.0%} to {pdrift['current_positive_rate']:.0%} "
                f"(change {pdrift['shift']:.0%}). This early warning works even before true "
                f"labels are available.",
                "prediction_shift", pdrift["shift"], cfg.get("prediction_shift_threshold", 0.10),
                "The model is making noticeably different decisions. Confirm with "
                "labelled data before acting."))
        return new

    # ── performance ─────────────────────────────────────────────
    def evaluate_performance(self, pm, batch_id: int) -> list:
        cfg = self.config.get("monitoring", {}).get("performance", {})
        new = []
        checks = [
            (pm.accuracy_alert, "Accuracy", "accuracy", pm.accuracy, cfg.get("min_accuracy", 0.75)),
            (pm.f1_alert, "F1-Score", "f1_score", pm.f1_score, cfg.get("min_f1_score", 0.70)),
            (pm.precision_alert, "Precision", "precision", pm.precision, cfg.get("min_precision", 0.70)),
            (pm.recall_alert, "Recall", "recall", pm.recall, cfg.get("min_recall", 0.70)),
        ]
        failing = [c for c in checks if c[0]]
        if failing:
            worst_gap = max(t - v for _, _, _, v, t in failing)
            level = AlertLevel.CRITICAL if worst_gap > 0.10 else AlertLevel.WARNING
            parts = [f"{label} {v:.3f} (min {t:.2f})" for _, label, _, v, t in failing]
            _, label, metric, value, thr = max(failing, key=lambda c: c[4] - c[3])
            new.append(self._create_alert(
                batch_id, level, AlertType.PERFORMANCE,
                f"{label} Below Threshold" if len(failing) == 1 else "Model Quality Below Threshold",
                "Below minimum: " + "; ".join(parts) + ".",
                metric, value, thr,
                "Compare with the drift results — if data drifted, retrain on recent "
                "labelled data. If not, review the labels and features for errors."))
        if pm.drop_alert and not failing:      # avoid a duplicate alert for the same batch
            drop = max(pm.accuracy_drop, pm.f1_drop)
            parts = []
            for name, cur, d in (("Accuracy", pm.accuracy, pm.accuracy_drop), ("F1", pm.f1_score, pm.f1_drop)):
                parts.append(f"{name} {cur:.3f} vs baseline {cur + d:.3f} ({-d * 100:+.1f} pts)")
            new.append(self._create_alert(
                batch_id, AlertLevel.WARNING, AlertType.PERFORMANCE, "Quality Dropped vs Baseline",
                "; ".join(parts) + ".", "drop_from_baseline", drop,
                cfg.get("max_drop_from_baseline", 0.05),
                "Performance is decaying compared with when the model was trained."))
        return new

    # ── bias ────────────────────────────────────────────────────
    def evaluate_bias(self, br, batch_id: int) -> list:
        cfg = self.config.get("monitoring", {}).get("bias", {})
        thr = cfg.get("demographic_parity_threshold", 0.10)
        if br.insufficient_data:
            return []
        if not br.bias_detected:
            return []
        severe = (br.demographic_parity_difference > 2 * thr
                  or br.demographic_parity_ratio < 0.6)
        return [self._create_alert(
            batch_id, AlertLevel.CRITICAL if severe else AlertLevel.WARNING, AlertType.BIAS,
            f"Fairness Issue on '{br.sensitive_feature}'",
            " ".join(r.rstrip(".") + "." for r in br.reasons),
            "demographic_parity_difference", br.demographic_parity_difference, thr,
            f"Group '{br.disfavored_group}' receives positive outcomes less often. Check "
            f"whether this is explained by legitimate factors; otherwise rebalance the "
            f"training data or apply a fairness constraint.")]

    # ── data quality ────────────────────────────────────────────
    def evaluate_data_quality(self, dq_report) -> list:
        if not dq_report.issues:
            return []
        level = AlertLevel.CRITICAL if (dq_report.missing_columns
                                        or dq_report.quality_score < 0.6) else AlertLevel.WARNING
        return [self._create_alert(
            0, level, AlertType.DATA_QUALITY, "Data Quality Issues",
            f"{len(dq_report.issues)} issue(s): " + "; ".join(dq_report.issues[:4]) + ".",
            "quality_score", dq_report.quality_score, None,
            "Fix the upstream data source (missing values, new categories, wrong units) "
            "before trusting the model's predictions.")]

    def add_system_alert(self, message: str, level: AlertLevel = AlertLevel.INFO, title="Notice"):
        return self._create_alert(0, level, AlertType.SYSTEM, title, message)

    # ── queries ─────────────────────────────────────────────────
    def get_all_alerts(self) -> list:
        return sorted(self.alerts, key=lambda a: (LEVEL_ORDER[a.level], a.batch_id, a.alert_id))

    def get_alerts_for_batch(self, batch_id: int) -> list:
        return [a for a in self.alerts if a.batch_id == batch_id]

    def get_critical_alerts(self) -> list:
        return [a for a in self.alerts if a.level == AlertLevel.CRITICAL]

    def get_alert_counts(self) -> dict:
        counts = {lvl.value: 0 for lvl in AlertLevel}
        for a in self.alerts:
            counts[a.level.value] += 1
        return counts

    def get_alerts_dataframe(self) -> pd.DataFrame:
        if not self.alerts:
            return pd.DataFrame()
        return pd.DataFrame([a.to_dict() for a in self.get_all_alerts()])
