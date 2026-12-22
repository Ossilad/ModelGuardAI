"""
ModelGuard AI - Performance Monitor Module
==========================================
Tracks model quality on every labelled production batch.

Metrics : Accuracy, Precision, Recall, F1, ROC-AUC, confusion matrix
Checks  : 1. fixed minimum thresholds (config.yaml)
          2. drop compared to the baseline (validation score at training
             time, or the first batch if no baseline is known)
          3. trend (slope) across the last N batches
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

from utils.helpers import load_config, setup_logger, timestamp_now

logger = setup_logger("PerformanceMonitor")


@dataclass
class PerformanceMetrics:
    batch_id: int
    timestamp: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    sample_count: int
    roc_auc: float = None
    positive_rate_true: float = None      # share of actual positives
    positive_rate_pred: float = None      # share predicted positive
    confusion_matrix: np.ndarray = field(default_factory=lambda: np.array([]))
    class_report: str = ""
    accuracy_alert: bool = False
    f1_alert: bool = False
    precision_alert: bool = False
    recall_alert: bool = False
    accuracy_drop: float = 0.0            # baseline − current (positive = worse)
    f1_drop: float = 0.0
    drop_alert: bool = False

    @property
    def any_alert(self) -> bool:
        return any([self.accuracy_alert, self.f1_alert, self.precision_alert,
                    self.recall_alert, self.drop_alert])

    def to_dict(self) -> dict:
        r = lambda v: None if v is None else round(float(v), 4)
        return {
            "batch_id": self.batch_id, "timestamp": self.timestamp,
            "accuracy": r(self.accuracy), "precision": r(self.precision),
            "recall": r(self.recall), "f1_score": r(self.f1_score), "f1": r(self.f1_score),
            "roc_auc": r(self.roc_auc), "sample_count": self.sample_count,
            "positive_rate_true": r(self.positive_rate_true),
            "positive_rate_pred": r(self.positive_rate_pred),
            "accuracy_drop": r(self.accuracy_drop), "f1_drop": r(self.f1_drop),
            "confusion_matrix": self.confusion_matrix.tolist()
            if isinstance(self.confusion_matrix, np.ndarray) else [],
            "accuracy_alert": self.accuracy_alert, "f1_alert": self.f1_alert,
            "alerts": {"accuracy": self.accuracy_alert, "f1": self.f1_alert,
                       "precision": self.precision_alert, "recall": self.recall_alert,
                       "drop": self.drop_alert},
        }


class PerformanceMonitor:
    def __init__(self, model=None, config: dict = None, baseline: dict = None):
        config = config or load_config()
        self.model = model                  # kept for backwards compatibility
        self.config = config
        p = config.get("monitoring", {}).get("performance", {})
        self.min_accuracy = float(p.get("min_accuracy", 0.75))
        self.min_f1 = float(p.get("min_f1_score", 0.70))
        self.min_precision = float(p.get("min_precision", 0.70))
        self.min_recall = float(p.get("min_recall", 0.70))
        self.max_drop = float(p.get("max_drop_from_baseline", 0.05))
        self.degradation_window = int(p.get("degradation_window", 3))
        self.history: list = []
        self.baseline = dict(baseline or {})
        self.baseline_source = "training validation split" if self.baseline else None

    def _compute(self, y_true, y_pred, y_score, batch_id) -> PerformanceMetrics:
        labels = np.unique(np.concatenate([y_true, y_pred]))
        binary = set(labels.tolist()) <= {0, 1}
        avg = "binary" if binary else "weighted"
        kw = dict(average=avg, zero_division=0)
        if binary:
            kw["pos_label"] = 1
        auc = None
        if binary and y_score is not None and len(np.unique(y_true)) == 2:
            try:
                auc = float(roc_auc_score(y_true, y_score))
            except ValueError:
                auc = None
        cm_labels = [0, 1] if binary else labels
        return PerformanceMetrics(
            batch_id=batch_id, timestamp=timestamp_now(),
            accuracy=float(accuracy_score(y_true, y_pred)),
            precision=float(precision_score(y_true, y_pred, **kw)),
            recall=float(recall_score(y_true, y_pred, **kw)),
            f1_score=float(f1_score(y_true, y_pred, **kw)),
            roc_auc=auc, sample_count=int(len(y_true)),
            positive_rate_true=float(np.mean(y_true == 1)) if binary else None,
            positive_rate_pred=float(np.mean(y_pred == 1)) if binary else None,
            confusion_matrix=confusion_matrix(y_true, y_pred, labels=cm_labels),
            class_report=classification_report(y_true, y_pred, zero_division=0),
        )

    def evaluate_predictions(self, y_true, y_pred, y_score=None,
                             batch_id: int = 0) -> PerformanceMetrics:
        y_true = np.asarray(y_true).astype(int)
        y_pred = np.asarray(y_pred).astype(int)
        mask = y_true >= 0                     # drop rows with unknown labels
        y_true, y_pred = y_true[mask], y_pred[mask]
        if y_score is not None:
            y_score = np.asarray(y_score)[mask]
        if len(y_true) == 0:
            raise ValueError("No valid labels in this batch.")

        m = self._compute(y_true, y_pred, y_score, batch_id)
        m.accuracy_alert = m.accuracy < self.min_accuracy
        m.f1_alert = m.f1_score < self.min_f1
        m.precision_alert = m.precision < self.min_precision
        m.recall_alert = m.recall < self.min_recall

        if not self.baseline:
            self.baseline = {"accuracy": m.accuracy, "f1_score": m.f1_score}
            self.baseline_source = "first production batch"
        m.accuracy_drop = self.baseline.get("accuracy", m.accuracy) - m.accuracy
        m.f1_drop = self.baseline.get("f1_score", m.f1_score) - m.f1_score
        m.drop_alert = max(m.accuracy_drop, m.f1_drop) > self.max_drop

        self.history.append(m)
        if m.any_alert:
            logger.warning(f"[Batch {batch_id}] performance alert: acc={m.accuracy:.3f}, "
                           f"F1={m.f1_score:.3f}, drop={m.accuracy_drop:+.3f}")
        return m

    def evaluate(self, X_batch: pd.DataFrame, y_true, batch_id: int = 0) -> PerformanceMetrics:
        """Old API: predicts with self.model then evaluates."""
        y_pred = self.model.predict(X_batch)
        score = None
        if hasattr(self.model, "predict_proba"):
            try:
                score = self.model.predict_proba(X_batch)[:, 1]
            except Exception:
                score = None
        return self.evaluate_predictions(y_true, y_pred, score, batch_id)

    def get_performance_trend(self) -> pd.DataFrame:
        return pd.DataFrame([m.to_dict() for m in self.history]) if self.history else pd.DataFrame()

    def get_degradation_summary(self) -> dict:
        if len(self.history) < 2:
            latest = self.history[-1] if self.history else None
            return {"trend": "insufficient_data", "direction": "unknown",
                    "latest_accuracy": round(latest.accuracy, 4) if latest else None,
                    "baseline_accuracy": round(self.baseline.get("accuracy", 0), 4)
                    if self.baseline else None,
                    "baseline_source": self.baseline_source,
                    "batches_analyzed": len(self.history)}
        window = self.history[-self.degradation_window:]
        x = np.arange(len(window))
        acc_slope = float(np.polyfit(x, [m.accuracy for m in window], 1)[0])
        f1_slope = float(np.polyfit(x, [m.f1_score for m in window], 1)[0])
        latest = self.history[-1]
        trend = "degrading" if acc_slope < -0.01 or f1_slope < -0.02 else \
                ("improving" if acc_slope > 0.01 else "stable")
        return {
            "trend": trend,
            "acc_slope": round(acc_slope, 5), "f1_slope": round(f1_slope, 5),
            "acc_drop_from_baseline": round(self.baseline.get("accuracy", 0) - latest.accuracy, 4),
            "f1_drop_from_baseline": round(self.baseline.get("f1_score", 0) - latest.f1_score, 4),
            "latest_accuracy": round(latest.accuracy, 4),
            "baseline_accuracy": round(self.baseline.get("accuracy", 0), 4),
            "baseline_f1": round(self.baseline.get("f1_score", 0), 4),
            "baseline_source": self.baseline_source,
            "batches_analyzed": len(window),
        }
