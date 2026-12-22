"""
ModelGuard AI - Bias (Fairness) Detection Module
=================================================
Checks whether the model treats groups of a sensitive attribute
(e.g. gender, age band, region) differently.

Metrics
  • Demographic Parity Difference (DPD) = max − min positive-prediction rate
  • Disparate Impact Ratio (DIR)        = min / max positive-prediction rate
                                          (US "80 % rule": DIR < 0.8 is a red flag)
  • Equalized Odds Difference (EOD)     = max gap in TPR or FPR between groups
                                          (needs true labels)

Groups smaller than `min_group_size` are shown but excluded from the
metrics because a handful of rows gives random, misleading rates – this
was a source of false bias alarms in the old version. A chi-square test
also checks that the gap is statistically significant, not just noise.

The detector works on predictions that the pipeline already computed, so
it never has to call model.predict() itself (that call was what broke
bias detection in the old CLI).
"""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from utils.helpers import is_numeric_series, load_config, safe_divide, setup_logger, timestamp_now

logger = setup_logger("BiasDetector")


def make_group_labels(values: pd.Series, reference: pd.Series = None, n_bins: int = 4) -> pd.Series:
    """
    Turn a sensitive column into readable group labels.
    Numeric columns with many values (e.g. age) are binned into ranges using
    the reference data's quartiles so groups stay comparable across batches.
    """
    ref = reference if reference is not None else values
    if is_numeric_series(ref) and ref.nunique() > 10:
        qs = np.unique(np.quantile(pd.to_numeric(ref, errors="coerce").dropna(),
                                   np.linspace(0, 1, n_bins + 1)))
        if len(qs) < 3:
            return values.astype(str)
        edges = qs.copy()
        edges[0], edges[-1] = -np.inf, np.inf
        labels = []
        for i in range(len(edges) - 1):
            lo = qs[i] if i > 0 else None
            hi = qs[i + 1] if i + 1 < len(qs) - 1 else None
            fmt = lambda v: f"{v:g}"
            if lo is None:
                labels.append(f"< {fmt(hi)}")
            elif hi is None:
                labels.append(f"≥ {fmt(lo)}")
            else:
                labels.append(f"{fmt(lo)}–{fmt(hi)}")
        out = pd.cut(pd.to_numeric(values, errors="coerce"), bins=edges, labels=labels,
                     right=False)
        return out.astype(object).where(out.notna(), "Missing").astype(str)
    return values.astype(object).where(values.notna(), "Missing").astype(str)


@dataclass
class GroupBiasMetrics:
    group_name: str
    group_value: str
    sample_count: int
    positive_prediction_rate: float
    true_positive_rate: float = None
    false_positive_rate: float = None
    accuracy: float = None
    actual_positive_rate: float = None
    included: bool = True                # False → too small, excluded from metrics


@dataclass
class BiasReport:
    batch_id: int
    timestamp: str
    sensitive_feature: str
    group_metrics: list = field(default_factory=list)
    demographic_parity_difference: float = 0.0
    demographic_parity_ratio: float = 1.0       # = disparate impact ratio
    equalized_odds_difference: float = None
    bias_detected: bool = False
    favored_group: str = None
    disfavored_group: str = None
    reasons: list = field(default_factory=list)
    insufficient_data: bool = False
    excluded_groups: list = field(default_factory=list)
    reference_group: str = None
    p_value: float = None                       # is the rate gap statistically real?

    @property
    def disparate_impact_ratio(self) -> float:
        return self.demographic_parity_ratio

    def to_dict(self) -> dict:
        r = lambda v: None if v is None else round(float(v), 4)
        return {
            "batch_id": self.batch_id, "timestamp": self.timestamp,
            "sensitive_feature": self.sensitive_feature,
            "dpd": r(self.demographic_parity_difference),
            "demographic_parity_difference": r(self.demographic_parity_difference),
            "dpr": r(self.demographic_parity_ratio),
            "dir": r(self.demographic_parity_ratio),
            "demographic_parity_ratio": r(self.demographic_parity_ratio),
            "eod": r(self.equalized_odds_difference),
            "bias": bool(self.bias_detected), "bias_detected": bool(self.bias_detected),
            "favored": self.favored_group, "favored_group": self.favored_group,
            "disfavored": self.disfavored_group,
            "p_value": None if self.p_value is None else round(float(self.p_value), 6),
            "reasons": self.reasons, "insufficient_data": self.insufficient_data,
            "excluded_groups": self.excluded_groups,
            "groups": [{
                "name": g.group_value, "n": g.sample_count,
                "pos_rate": r(g.positive_prediction_rate),
                "actual_pos_rate": r(g.actual_positive_rate),
                "tpr": r(g.true_positive_rate), "fpr": r(g.false_positive_rate),
                "accuracy": r(g.accuracy), "included": g.included,
            } for g in self.group_metrics],
        }


class BiasDetector:
    def __init__(self, model=None, sensitive_feature: str = "gender", config: dict = None):
        config = config or load_config()
        self.model = model
        self.sensitive_feature = sensitive_feature
        b = config.get("monitoring", {}).get("bias", {})
        self.dpd_threshold = float(b.get("demographic_parity_threshold", 0.10))
        self.dir_threshold = float(b.get("disparate_impact_threshold", 0.80))
        self.eod_threshold = float(b.get("equalized_odds_threshold", 0.15))
        self.min_group_size = int(b.get("min_group_size", 20))
        self.alpha = float(b.get("significance_level", 0.05))
        self.history: list = []

    def analyze_predictions(self, groups, y_pred, y_true=None, batch_id: int = 0) -> BiasReport:
        groups = pd.Series(np.asarray(groups)).astype(str).reset_index(drop=True)
        y_pred = (np.asarray(y_pred) == 1).astype(int)
        has_labels = y_true is not None
        if has_labels:
            y_true = np.asarray(y_true).astype(int)
            valid = y_true >= 0

        gms = []
        for g in sorted(groups.unique()):
            idx = (groups == g).to_numpy()
            preds = y_pred[idx]
            gm = GroupBiasMetrics(group_name=self.sensitive_feature, group_value=str(g),
                                  sample_count=int(idx.sum()),
                                  positive_prediction_rate=float(preds.mean()) if len(preds) else 0.0,
                                  included=bool(idx.sum() >= self.min_group_size))
            if has_labels:
                v = idx & valid
                yt, yp = y_true[v], y_pred[v]
                if len(yt):
                    gm.accuracy = float((yt == yp).mean())
                    gm.actual_positive_rate = float((yt == 1).mean())
                    if (yt == 1).any():
                        gm.true_positive_rate = float(yp[yt == 1].mean())
                    if (yt == 0).any():
                        gm.false_positive_rate = float(yp[yt == 0].mean())
            gms.append(gm)

        report = BiasReport(batch_id=batch_id, timestamp=timestamp_now(),
                            sensitive_feature=self.sensitive_feature, group_metrics=gms)
        eligible = [g for g in gms if g.included]
        report.excluded_groups = [g.group_value for g in gms if not g.included]

        if len(eligible) < 2:
            report.insufficient_data = True
            report.reasons = [f"Fewer than 2 groups have ≥ {self.min_group_size} rows — "
                              f"fairness cannot be measured reliably for this batch."]
            self.history.append(report)
            return report

        rates = [g.positive_prediction_rate for g in eligible]
        hi, lo = int(np.argmax(rates)), int(np.argmin(rates))
        report.demographic_parity_difference = float(rates[hi] - rates[lo])
        report.demographic_parity_ratio = float(safe_divide(rates[lo], rates[hi], 1.0))
        report.favored_group = eligible[hi].group_value
        report.disfavored_group = eligible[lo].group_value
        report.reference_group = max(eligible, key=lambda g: g.sample_count).group_value

        eod_significant = False
        if has_labels:
            gaps = []
            for kind, actual in (("tpr", 1), ("fpr", 0)):
                rows, err_rates = [], []
                for g in eligible:
                    idx = ((groups == g.group_value).to_numpy() & valid & (y_true == actual))
                    if idx.sum() >= 10:
                        pos = int(y_pred[idx].sum())
                        rows.append([pos, int(idx.sum()) - pos])
                        err_rates.append(pos / idx.sum())
                if len(err_rates) > 1:
                    gaps.append(max(err_rates) - min(err_rates))
                    t = np.array(rows)
                    t = t[:, t.sum(axis=0) > 0]
                    if t.shape[1] == 2 and stats.chi2_contingency(t)[1] < self.alpha \
                            and max(err_rates) - min(err_rates) > self.eod_threshold:
                        eod_significant = True
            report.equalized_odds_difference = float(max(gaps)) if gaps else None

        # Chi-square test: is the difference in positive rates more than random noise?
        table = np.array([[round(g.positive_prediction_rate * g.sample_count),
                           g.sample_count - round(g.positive_prediction_rate * g.sample_count)]
                          for g in eligible])
        table = table[:, table.sum(axis=0) > 0]
        if table.shape[1] == 2:
            report.p_value = float(stats.chi2_contingency(table)[1])
        else:
            report.p_value = 1.0
        significant = report.p_value < self.alpha

        reasons = []
        if not significant:
            pass  # gaps below are within random variation for this batch size
        elif report.demographic_parity_difference > self.dpd_threshold:
            reasons.append(
                f"Positive-rate gap is {report.demographic_parity_difference:.1%} "
                f"(limit {self.dpd_threshold:.0%}): '{report.favored_group}' "
                f"{rates[hi]:.1%} vs '{report.disfavored_group}' {rates[lo]:.1%}")
        if significant and report.demographic_parity_ratio < self.dir_threshold:
            reasons.append(
                f"Disparate impact ratio {report.demographic_parity_ratio:.2f} is below the "
                f"{self.dir_threshold:.2f} '80% rule'")
        if eod_significant:
            reasons.append(
                f"Error rates differ between groups (equalized-odds gap "
                f"{report.equalized_odds_difference:.1%}, limit {self.eod_threshold:.0%})")
        report.reasons = reasons
        report.bias_detected = bool(reasons)
        if report.bias_detected:
            logger.warning(f"[Batch {batch_id}] bias on '{self.sensitive_feature}': "
                           + "; ".join(reasons))
        self.history.append(report)
        return report

    def analyze(self, X_batch: pd.DataFrame, y_true=None, batch_id: int = 0) -> BiasReport:
        """Old API: predicts with self.model (sensitive column must be numeric-encoded)."""
        groups = X_batch[self.sensitive_feature]
        X = X_batch
        if hasattr(self.model, "feature_names_in_"):
            X = X_batch[[c for c in self.model.feature_names_in_]]
        return self.analyze_predictions(groups, self.model.predict(X), y_true, batch_id)

    def get_bias_trend(self) -> pd.DataFrame:
        return pd.DataFrame([r.to_dict() for r in self.history]) if self.history else pd.DataFrame()

    def get_group_rate_matrix(self) -> pd.DataFrame:
        return pd.DataFrame([{"batch_id": r.batch_id, "group": g.group_value,
                              "positive_rate": g.positive_prediction_rate,
                              "sample_count": g.sample_count}
                             for r in self.history for g in r.group_metrics])
