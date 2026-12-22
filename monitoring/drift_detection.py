"""
ModelGuard AI - Drift Detection Module
=======================================
Detects data drift between the reference (training) data and each new
production batch.

  Numeric features      → Kolmogorov–Smirnov two-sample test
  Categorical features  → Chi-square test of homogeneity
  Every feature         → Population Stability Index (PSI) for magnitude
  Model output          → Prediction drift: has the share of each predicted
                          class changed? (Chi-square + absolute change)

A feature is "drifted" when its test p-value < threshold.
The whole batch has "dataset drift" when the share of drifted features
≥ drift_share_threshold (default 30 %). Looking at the share instead of
"any single feature" avoids false alarms caused by testing many features
at once (multiple-testing problem) – the old version flagged drift even on
clean data.
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from utils.helpers import (is_numeric_series, load_config, setup_logger,
                           timestamp_now)

logger = setup_logger("DriftDetector")
EPS = 1e-4


def _smoothed(counts: np.ndarray) -> np.ndarray:
    """Laplace (add-0.5) smoothing so empty bins don't make PSI explode."""
    counts = np.asarray(counts, float) + 0.5
    return counts / counts.sum()


# ─────────────────────────────────────────────────────────────
#  STATISTICS
# ─────────────────────────────────────────────────────────────

def psi_numeric(ref: np.ndarray, cur: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index with quantile bins taken from the reference."""
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    if len(ref) == 0 or len(cur) == 0:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:                       # almost-constant feature
        edges = np.unique(np.concatenate([edges, [edges[0] - 1, edges[-1] + 1]]))
    edges[0], edges[-1] = -np.inf, np.inf
    r = _smoothed(np.histogram(ref, edges)[0])
    c = _smoothed(np.histogram(cur, edges)[0])
    return float(np.sum((c - r) * np.log(c / r)))


def psi_categorical(ref: pd.Series, cur: pd.Series) -> float:
    cats = sorted(set(ref.astype(str)) | set(cur.astype(str)))
    r = _smoothed(ref.astype(str).value_counts().reindex(cats, fill_value=0).to_numpy())
    c = _smoothed(cur.astype(str).value_counts().reindex(cats, fill_value=0).to_numpy())
    return float(np.sum((c - r) * np.log(c / r)))


def psi_label(psi: float, moderate: float = 0.10, major: float = 0.25) -> str:
    if psi >= major:
        return "high"
    if psi >= moderate:
        return "moderate"
    return "low"


# ─────────────────────────────────────────────────────────────
#  DATA CLASSES
# ─────────────────────────────────────────────────────────────

@dataclass
class FeatureDriftResult:
    feature_name: str
    feature_type: str               # numerical | categorical
    test_name: str                  # KS | Chi-square
    statistic: float                # raw test statistic
    p_value: float
    drift_score: float              # 0–1 distance (KS stat, or total-variation distance)
    psi: float
    drift_detected: bool
    severity: str                   # low | moderate | high
    reference_mean: Optional[float] = None
    current_mean: Optional[float] = None
    reference_std: Optional[float] = None
    current_std: Optional[float] = None
    top_shift: str = ""             # e.g. "Male: 50% → 65%" for categoricals

    # Backwards-compatible alias used by older dashboards
    @property
    def ks_statistic(self) -> float:
        return self.drift_score

    @property
    def mean_shift(self) -> float:
        if self.reference_mean is None or self.current_mean is None:
            return 0.0
        return abs(self.current_mean - self.reference_mean)

    def to_dict(self) -> dict:
        r = lambda v, n=4: None if v is None else round(float(v), n)
        return {
            "name": self.feature_name, "type": self.feature_type, "test": self.test_name,
            "statistic": r(self.statistic), "p": r(self.p_value, 6),
            "score": r(self.drift_score), "ks": r(self.drift_score), "psi": r(self.psi),
            "drift": bool(self.drift_detected), "severity": self.severity,
            "ref_mean": r(self.reference_mean, 3), "cur_mean": r(self.current_mean, 3),
            "ref_std": r(self.reference_std, 3), "cur_std": r(self.current_std, 3),
            "top_shift": self.top_shift,
        }


@dataclass
class DriftReport:
    batch_id: int
    timestamp: str
    feature_results: list = field(default_factory=list)
    overall_drift_score: float = 0.0     # mean drift_score across features
    drift_detected: bool = False         # dataset-level drift
    drifted_features: list = field(default_factory=list)
    total_features_tested: int = 0
    pct_features_drifted: float = 0.0
    max_psi: float = 0.0
    severity: str = "none"               # none | low | moderate | high
    prediction_drift: Optional[dict] = None

    def to_dict(self) -> dict:
        return {
            "batch_id": self.batch_id,
            "timestamp": self.timestamp,
            "overall_score": round(self.overall_drift_score, 4),
            "overall_drift_score": round(self.overall_drift_score, 4),
            "drift_detected": bool(self.drift_detected),
            "drifted_features": list(self.drifted_features),
            "total_features_tested": self.total_features_tested,
            "pct_drifted": round(self.pct_features_drifted, 2),
            "max_psi": round(self.max_psi, 4),
            "severity": self.severity,
            "prediction_drift": self.prediction_drift,
            "features": [f.to_dict() for f in self.feature_results],
        }


# ─────────────────────────────────────────────────────────────
#  DETECTOR
# ─────────────────────────────────────────────────────────────

class DriftDetector:
    """
    Usage:
        det = DriftDetector(train_features_raw, config, reference_scores=probas)
        report = det.detect(batch_features_raw, batch_id=1, current_scores=probas)
    Works on RAW (un-encoded) data so categorical columns get a proper
    Chi-square test instead of a KS test on arbitrary label codes.
    """

    def __init__(self, reference_data: pd.DataFrame, config: dict = None,
                 reference_predictions: np.ndarray = None):
        config = config or load_config()
        self.config = config
        d = config.get("monitoring", {}).get("drift", {})
        self.ks_alpha = float(d.get("ks_test_pvalue_threshold", 0.05))
        self.chi2_alpha = float(d.get("chi2_pvalue_threshold", 0.05))
        self.psi_moderate = float(d.get("psi_threshold", 0.10))
        self.psi_major = float(d.get("psi_critical", 0.25))
        self.share_threshold = float(d.get("drift_share_threshold", 0.30))
        self.critical_share = float(d.get("critical_share_threshold", 0.50))
        self.pred_shift_threshold = float(d.get("prediction_shift_threshold", 0.10))

        self.reference_data = reference_data.copy()
        self.numeric_features = [c for c in reference_data.columns
                                 if is_numeric_series(reference_data[c])]
        self.categorical_features = [c for c in reference_data.columns
                                     if c not in self.numeric_features]
        self.reference_predictions = (None if reference_predictions is None
                                      else pd.Series(np.asarray(reference_predictions)).astype(str))
        self.drift_history: list = []
        logger.info(f"DriftDetector ready: {len(self.numeric_features)} numeric, "
                    f"{len(self.categorical_features)} categorical features")

    # ── single feature tests ────────────────────────────────────
    def _test_numeric(self, feature, cur: pd.Series) -> Optional[FeatureDriftResult]:
        ref_v = pd.to_numeric(self.reference_data[feature], errors="coerce").dropna().to_numpy()
        cur_v = pd.to_numeric(cur, errors="coerce").dropna().to_numpy()
        if len(ref_v) < 10 or len(cur_v) < 10:
            return None
        ks, p = stats.ks_2samp(ref_v, cur_v)
        psi = psi_numeric(ref_v, cur_v)
        return FeatureDriftResult(
            feature_name=feature, feature_type="numerical", test_name="KS",
            statistic=float(ks), p_value=float(p), drift_score=float(ks), psi=psi,
            drift_detected=bool(p < self.ks_alpha),
            severity=psi_label(psi, self.psi_moderate, self.psi_major),
            reference_mean=float(ref_v.mean()), current_mean=float(cur_v.mean()),
            reference_std=float(ref_v.std()), current_std=float(cur_v.std()),
        )

    def _test_categorical(self, feature, cur: pd.Series) -> Optional[FeatureDriftResult]:
        ref_s = self.reference_data[feature].dropna().astype(str)
        cur_s = cur.dropna().astype(str)
        if len(ref_s) < 10 or len(cur_s) < 10:
            return None
        cats = sorted(set(ref_s) | set(cur_s))
        ref_c = ref_s.value_counts().reindex(cats, fill_value=0)
        cur_c = cur_s.value_counts().reindex(cats, fill_value=0)
        table = np.vstack([ref_c.to_numpy(), cur_c.to_numpy()])
        table = table[:, table.sum(axis=0) > 0]
        if table.shape[1] < 2:
            chi2, p = 0.0, 1.0
        else:
            chi2, p, _, _ = stats.chi2_contingency(table)
        ref_p, cur_p = ref_c / ref_c.sum(), cur_c / cur_c.sum()
        tvd = float(0.5 * np.abs(ref_p - cur_p).sum())
        top = (cur_p - ref_p).abs().idxmax()
        psi = psi_categorical(ref_s, cur_s)
        return FeatureDriftResult(
            feature_name=feature, feature_type="categorical", test_name="Chi-square",
            statistic=float(chi2), p_value=float(p), drift_score=tvd, psi=psi,
            drift_detected=bool(p < self.chi2_alpha),
            severity=psi_label(psi, self.psi_moderate, self.psi_major),
            top_shift=f"{top}: {ref_p[top]:.0%} → {cur_p[top]:.0%}",
        )

    def _prediction_drift(self, predictions) -> Optional[dict]:
        """
        Compare the share of each predicted class with the reference.
        We deliberately do NOT compare raw probability scores: on its own
        training data a model is over-confident, so score distributions differ
        even when nothing has changed (this gave false alarms).
        """
        if self.reference_predictions is None or predictions is None or len(predictions) < 10:
            return None
        cur = pd.Series(np.asarray(predictions)).astype(str)
        ref = self.reference_predictions
        cats = sorted(set(ref) | set(cur))
        rc = ref.value_counts().reindex(cats, fill_value=0)
        cc = cur.value_counts().reindex(cats, fill_value=0)
        table = np.vstack([rc.to_numpy(), cc.to_numpy()])
        table = table[:, table.sum(axis=0) > 0]
        p = float(stats.chi2_contingency(table)[1]) if table.shape[1] > 1 else 1.0
        rp, cp = rc / rc.sum(), cc / cc.sum()
        shift = float(0.5 * np.abs(rp - cp).sum())
        pos = "1" if "1" in cats else cats[-1]
        return {
            "p": round(p, 6), "shift": round(shift, 4),
            "psi": round(psi_categorical(ref, cur), 4),
            "reference_positive_rate": round(float(rp[pos]), 4),
            "current_positive_rate": round(float(cp[pos]), 4),
            "drift": bool(p < self.ks_alpha and shift >= self.pred_shift_threshold),
        }

    # ── public API ──────────────────────────────────────────────
    def detect(self, current_data: pd.DataFrame, batch_id: int = 0,
               current_predictions: np.ndarray = None) -> DriftReport:
        results = []
        for feat in self.numeric_features + self.categorical_features:
            if feat not in current_data.columns:
                logger.warning(f"[Batch {batch_id}] feature '{feat}' missing — skipped")
                continue
            tester = self._test_numeric if feat in self.numeric_features else self._test_categorical
            r = tester(feat, current_data[feat])
            if r is not None:
                results.append(r)

        drifted = [r.feature_name for r in results if r.drift_detected]
        n = len(results)
        share = len(drifted) / n if n else 0.0
        overall = float(np.mean([r.drift_score for r in results])) if n else 0.0
        max_psi = float(max([r.psi for r in results], default=0.0))
        dataset_drift = share >= self.share_threshold

        if dataset_drift and (share >= self.critical_share or max_psi >= self.psi_major):
            severity = "high"
        elif dataset_drift:
            severity = "moderate"
        elif drifted:
            severity = "low"
        else:
            severity = "none"

        report = DriftReport(
            batch_id=batch_id, timestamp=timestamp_now(), feature_results=results,
            overall_drift_score=overall, drift_detected=dataset_drift,
            drifted_features=drifted, total_features_tested=n,
            pct_features_drifted=share * 100, max_psi=max_psi, severity=severity,
            prediction_drift=self._prediction_drift(current_predictions),
        )
        self.drift_history.append(report)
        logger.info(f"Batch {batch_id}: drift score={overall:.4f}, drifted={len(drifted)}/{n}, "
                    f"dataset_drift={dataset_drift}, severity={severity}")
        return report

    def get_drift_trend(self) -> pd.DataFrame:
        return pd.DataFrame([{
            "batch_id": r.batch_id, "timestamp": r.timestamp,
            "drift_score": r.overall_drift_score, "drift_detected": r.drift_detected,
            "pct_features_drifted": r.pct_features_drifted, "max_psi": r.max_psi,
        } for r in self.drift_history])

    def get_feature_drift_matrix(self, metric: str = "drift_score") -> pd.DataFrame:
        """Rows = batches, columns = features (for the heatmap)."""
        if not self.drift_history:
            return pd.DataFrame()
        records = {f"Batch {r.batch_id}": {f.feature_name: getattr(f, metric)
                                           for f in r.feature_results}
                   for r in self.drift_history}
        return pd.DataFrame(records).T
