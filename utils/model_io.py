"""
ModelGuard AI - Model I/O & Preprocessing
==========================================
One place that knows how to:
  • turn raw tabular data into model-ready numbers (Preprocessor)
  • load a model bundle (.pkl) – old or new format, with clear errors
  • auto-train a baseline model from any training CSV
  • save a model bundle

Before this module existed, the CLI, the Flask server and the Streamlit
app each had their own slightly different encoding code, which is why
bias detection silently failed in the CLI.
"""

import io
import pickle
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from utils.helpers import is_numeric_series, load_config

UNSEEN_CODE = -1


def label_str(v) -> str:
    """Normalise a class label: 1, 1.0, '1' → '1'; True → 'True'."""
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v)


# ─────────────────────────────────────────────────────────────
#  PREPROCESSOR
# ─────────────────────────────────────────────────────────────

class Preprocessor:
    """
    Encodes categorical columns to integer codes and fills missing values.

    • categories seen in training → 0, 1, 2 …
    • unseen categories / missing  → -1  (instead of crashing or silently
      pretending they are the first category, as the old code did)
    • missing numeric values       → training median
    """

    def __init__(self, feature_cols: list, encoders: dict = None, medians: dict = None):
        self.feature_cols = list(feature_cols)
        self.encoders = {k: list(map(str, v)) for k, v in (encoders or {}).items()}
        self.medians = dict(medians or {})

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        for col in self.feature_cols:
            if col not in df.columns:
                continue
            s = df[col]
            if is_numeric_series(s) and col not in self.encoders:
                med = s.median()
                self.medians[col] = float(med) if pd.notna(med) else 0.0
            elif col not in self.encoders:
                self.encoders[col] = sorted(s.dropna().astype(str).unique().tolist())
        return self

    @property
    def categorical_cols(self) -> list:
        return [c for c in self.feature_cols if c in self.encoders]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.feature_cols if c not in df.columns]
        if missing:
            raise ValueError(
                f"These columns are required by the model but missing in the data: {missing}"
            )
        out = pd.DataFrame(index=df.index)
        for col in self.feature_cols:
            s = df[col]
            if col in self.encoders:
                mapping = {v: i for i, v in enumerate(self.encoders[col])}
                out[col] = s.map(lambda v: mapping.get(str(v), UNSEEN_CODE)
                                 if v is not None and not (isinstance(v, float) and np.isnan(v))
                                 else UNSEEN_CODE).astype("int64")
            else:
                num = pd.to_numeric(s, errors="coerce").astype("float64")
                out[col] = num.fillna(self.medians.get(col, 0.0))
        return out


# ─────────────────────────────────────────────────────────────
#  MODEL BUNDLE
# ─────────────────────────────────────────────────────────────

@dataclass
class ModelBundle:
    model: object
    feature_cols: list
    encoders: dict = field(default_factory=dict)       # col → list of classes
    medians: dict = field(default_factory=dict)
    target_col: str = None
    target_classes: list = None                        # original labels, index = code
    sensitive_feature: str = None
    baseline_metrics: dict = field(default_factory=dict)
    algorithm: str = ""
    source: str = "uploaded"                           # uploaded | auto-trained | sample
    sklearn_version: str = ""
    created_at: str = ""
    warnings: list = field(default_factory=list)

    @property
    def preprocessor(self) -> Preprocessor:
        return Preprocessor(self.feature_cols, self.encoders, self.medians)

    @property
    def model_name(self) -> str:
        m = self.model
        if hasattr(m, "steps"):
            m = m.steps[-1][1]
        return type(m).__name__

    def encode_target(self, y: pd.Series) -> np.ndarray:
        """Map raw labels to the integer codes the model predicts."""
        if self.target_classes:
            mapping = {str(c): i for i, c in enumerate(self.target_classes)}
            codes = y.map(lambda v: mapping.get(label_str(v), -1))
            return codes.to_numpy(dtype="int64")
        return pd.to_numeric(y, errors="coerce").fillna(-1).to_numpy(dtype="int64")

    def predict(self, X_enc: pd.DataFrame):
        """Return (predictions, positive-class probabilities or None)."""
        y_pred = np.asarray(self.model.predict(X_enc))
        proba = None
        if hasattr(self.model, "predict_proba"):
            try:
                p = self.model.predict_proba(X_enc)
                if p.ndim == 2 and p.shape[1] == 2:
                    proba = p[:, 1]
                elif p.ndim == 2:
                    proba = p.max(axis=1)
            except Exception:
                proba = None
        return y_pred, proba

    def info(self) -> dict:
        return {
            "name": self.model_name,
            "algorithm": self.algorithm or self.model_name,
            "source": self.source,
            "n_features": len(self.feature_cols),
            "feature_cols": self.feature_cols,
            "categorical_cols": list(self.encoders.keys()),
            "target_col": self.target_col,
            "target_classes": self.target_classes,
            "baseline_metrics": self.baseline_metrics,
            "sklearn_version": self.sklearn_version,
            "created_at": self.created_at,
            "warnings": self.warnings,
        }

    def to_payload(self) -> dict:
        return {
            "model": self.model, "feature_cols": self.feature_cols,
            "encoders": self.encoders, "medians": self.medians,
            "target_col": self.target_col, "target_classes": self.target_classes,
            "sensitive_feature": self.sensitive_feature,
            "baseline_metrics": self.baseline_metrics, "algorithm": self.algorithm,
            "sklearn_version": self.sklearn_version, "created_at": self.created_at,
            "format": "modelguard-bundle-v2",
        }


def save_model_bundle(bundle: ModelBundle, path) -> None:
    with open(path, "wb") as f:
        pickle.dump(bundle.to_payload(), f)


def load_model_bundle(source, source_label: str = "uploaded") -> ModelBundle:
    """
    Load a model from a path or raw bytes.

    Supports:
      • ModelGuard v2 bundles (this version)
      • v1 bundles from the old project ({'model','encoders','feature_cols'}
        with sklearn LabelEncoder objects)
      • a plain fitted scikit-learn estimator / Pipeline
    """
    raw = source if isinstance(source, (bytes, bytearray)) else open(source, "rb").read()
    caught = []
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            payload = pickle.load(io.BytesIO(raw))
        except Exception as exc:
            raise ValueError(
                f"Could not open the model file ({type(exc).__name__}: {exc}). "
                "It was probably saved with a different scikit-learn/Python version. "
                "Tip: leave the model empty and ModelGuard will auto-train one."
            ) from exc
        caught = [str(x.message).split(".")[0] for x in w
                  if "InconsistentVersion" in type(x.message).__name__
                  or "version" in str(x.message).lower()]

    if isinstance(payload, dict) and "model" in payload:
        model = payload["model"]
        encoders = {}
        for col, enc in (payload.get("encoders") or {}).items():
            classes = getattr(enc, "classes_", enc)            # LabelEncoder or list
            encoders[col] = [str(c) for c in list(classes)]
        feat_cols = list(payload.get("feature_cols") or [])
        bundle = ModelBundle(
            model=model, feature_cols=feat_cols, encoders=encoders,
            medians=payload.get("medians") or {},
            target_col=payload.get("target_col"),
            target_classes=payload.get("target_classes"),
            sensitive_feature=payload.get("sensitive_feature"),
            baseline_metrics=payload.get("baseline_metrics") or {},
            algorithm=payload.get("algorithm", ""),
            sklearn_version=payload.get("sklearn_version", ""),
            created_at=payload.get("created_at", ""),
        )
    else:
        model = payload
        bundle = ModelBundle(model=model, feature_cols=[])

    if not hasattr(bundle.model, "predict"):
        raise ValueError("The .pkl file does not contain a model with a predict() method.")

    if not bundle.feature_cols and hasattr(bundle.model, "feature_names_in_"):
        bundle.feature_cols = [str(c) for c in bundle.model.feature_names_in_]

    bundle.source = source_label
    if caught:
        bundle.warnings.append(
            f"Model was saved with a different scikit-learn version than the installed "
            f"{sklearn.__version__}; results may differ slightly. Re-run "
            f"generate_data_and_model.py (or let ModelGuard auto-train) to fix."
        )
    return bundle


# ─────────────────────────────────────────────────────────────
#  AUTO-TRAINING
# ─────────────────────────────────────────────────────────────

def _make_estimator(cfg: dict):
    algo = cfg.get("algorithm", "random_forest")
    seed = cfg.get("random_seed", 42)
    if algo == "gradient_boosting":
        return GradientBoostingClassifier(random_state=seed), "Gradient Boosting"
    if algo == "logistic_regression":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)), \
            "Logistic Regression"
    return RandomForestClassifier(
        n_estimators=cfg.get("n_estimators", 150), max_depth=cfg.get("max_depth", 8),
        min_samples_split=10, random_state=seed, n_jobs=-1,
    ), "Random Forest"


def train_baseline_model(train_df: pd.DataFrame, target_col: str,
                         sensitive_feature: str = None, exclude_cols: list = None,
                         config: dict = None) -> ModelBundle:
    """
    Train a baseline classifier on the reference data so users can monitor
    any CSV dataset even without their own .pkl model.
    """
    config = config or load_config()
    mcfg = config.get("model", {})
    if target_col not in train_df.columns:
        raise ValueError(f"Target column '{target_col}' not found in the training data.")

    df = train_df.dropna(subset=[target_col]).copy()
    exclude = set(exclude_cols or []) | {target_col}
    feature_cols = [c for c in df.columns if c not in exclude]
    # drop ID-like columns (unique per row text) – they only add noise
    feature_cols = [c for c in feature_cols
                    if is_numeric_series(df[c]) or df[c].nunique() < 0.5 * len(df)]
    if not feature_cols:
        raise ValueError("No usable feature columns found in the training data.")

    # Target → integer codes
    y_raw = df[target_col]
    y_str = y_raw.map(label_str)
    classes = sorted(y_str.unique())
    if len(classes) < 2:
        raise ValueError(f"Target column '{target_col}' has only one class — cannot train.")
    if len(classes) > 20:
        raise ValueError(f"Target column '{target_col}' has {len(classes)} distinct values; "
                         "ModelGuard monitors classification models (≤ 20 classes).")
    if set(classes) <= {"0", "1"}:
        classes = ["0", "1"]
    target_classes = classes
    mapping = {c: i for i, c in enumerate(classes)}
    y = y_str.map(mapping).to_numpy("int64")

    pre = Preprocessor(feature_cols).fit(df)
    X = pre.transform(df)

    strat = y if np.bincount(y).min() >= 2 else None
    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y, test_size=mcfg.get("test_size", 0.2),
        random_state=mcfg.get("random_seed", 42), stratify=strat)

    est, algo_name = _make_estimator(mcfg)
    est.fit(X_tr, y_tr)

    y_hat = est.predict(X_val)
    avg = "binary" if len(classes) == 2 else "weighted"
    metrics = {
        "accuracy": float(accuracy_score(y_val, y_hat)),
        "precision": float(precision_score(y_val, y_hat, average=avg, zero_division=0)),
        "recall": float(recall_score(y_val, y_hat, average=avg, zero_division=0)),
        "f1_score": float(f1_score(y_val, y_hat, average=avg, zero_division=0)),
        "validation_rows": int(len(y_val)),
    }
    if len(classes) == 2 and hasattr(est, "predict_proba") and len(np.unique(y_val)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_val, est.predict_proba(X_val)[:, 1]))

    # Refit on all data for monitoring
    est.fit(X, y)

    return ModelBundle(
        model=est, feature_cols=feature_cols, encoders=pre.encoders, medians=pre.medians,
        target_col=target_col, target_classes=target_classes,
        sensitive_feature=sensitive_feature, baseline_metrics=metrics,
        algorithm=algo_name, source="auto-trained",
        sklearn_version=sklearn.__version__,
        created_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    )
