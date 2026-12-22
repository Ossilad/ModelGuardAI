"""
ModelGuard AI - Utility Module
Logging, configuration loading, CSV reading and small helpers shared
by every part of the system.
"""

import copy
import io
import logging
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# Project root (folder that contains config/, monitoring/, utils/ …)
ROOT = Path(__file__).resolve().parent.parent

APP_VERSION = "2.0.0"


# ─────────────────────────────────────────────────────────────
#  CONFIG
# ─────────────────────────────────────────────────────────────

DEFAULT_CONFIG = {
    "monitoring": {
        "drift": {
            "ks_test_pvalue_threshold": 0.05,
            "chi2_pvalue_threshold": 0.05,
            "psi_threshold": 0.10,
            "psi_critical": 0.25,
            "drift_share_threshold": 0.30,
            "critical_share_threshold": 0.50,
            "prediction_shift_threshold": 0.10,
        },
        "performance": {
            "min_accuracy": 0.75, "min_f1_score": 0.70,
            "min_precision": 0.70, "min_recall": 0.70,
            "max_drop_from_baseline": 0.05, "degradation_window": 3,
        },
        "bias": {
            "demographic_parity_threshold": 0.10,
            "disparate_impact_threshold": 0.80,
            "equalized_odds_threshold": 0.15,
            "min_group_size": 20,
            "significance_level": 0.05,
        },
        "data_quality": {"max_missing_pct": 5.0, "max_out_of_range_pct": 5.0},
    },
    "health_score": {"weights": {"drift": 0.30, "performance": 0.40,
                                 "bias": 0.20, "data_quality": 0.10}},
    "model": {"algorithm": "random_forest", "n_estimators": 150, "max_depth": 8,
              "test_size": 0.20, "random_seed": 42},
    "pipeline": {"default_batches": 5},
    "alerts": {"enabled": True},
    "storage": {"history_db": "storage/modelguard_history.db",
                "uploads_dir": "storage/uploads", "reports_dir": "reports",
                "max_upload_mb": 50},
    "logging": {"level": "INFO", "console_level": "ERROR",
                "log_to_file": True, "log_file": "logs/modelguard.log"},
    "dashboard": {"title": "ModelGuard AI",
                  "subtitle": "ML Model Monitoring & Observability Platform",
                  "version": APP_VERSION},
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


_CONFIG_CACHE = {}


def load_config(config_path: str = None) -> dict:
    """
    Load config/config.yaml and merge it over the built-in defaults, so a
    missing key never crashes the app. Works from any working directory.
    """
    path = Path(config_path) if config_path else ROOT / "config" / "config.yaml"
    if not path.is_absolute() and not path.exists():
        path = ROOT / path
    key = str(path)
    if key in _CONFIG_CACHE:
        return copy.deepcopy(_CONFIG_CACHE[key])

    loaded = {}
    try:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                loaded = yaml.safe_load(f) or {}
    except Exception as exc:  # malformed YAML → fall back to defaults
        print(f"[ModelGuard] Could not read config ({exc}); using defaults.")
    cfg = _deep_merge(DEFAULT_CONFIG, loaded)
    _CONFIG_CACHE[key] = cfg
    return copy.deepcopy(cfg)


def resolve_path(p: str) -> Path:
    """Turn a project-relative path into an absolute one."""
    p = Path(p)
    return p if p.is_absolute() else ROOT / p


# ─────────────────────────────────────────────────────────────
#  LOGGING
# ─────────────────────────────────────────────────────────────

def setup_logger(name: str = "ModelGuardAI", config: dict = None) -> logging.Logger:
    """
    Logger that writes everything to logs/modelguard.log and only
    warnings (configurable) to the terminal, so CLI output stays clean.
    """
    logger = logging.getLogger(f"modelguard.{name}")
    if logger.handlers:                      # already configured (Streamlit reruns)
        return logger

    config = config or load_config()
    log_cfg = config.get("logging", {})
    level = getattr(logging, str(log_cfg.get("level", "INFO")).upper(), logging.INFO)
    console_level = getattr(logging, str(log_cfg.get("console_level", "ERROR")).upper(),
                            logging.ERROR)

    logger.setLevel(level)
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                            datefmt="%Y-%m-%d %H:%M:%S")

    ch = logging.StreamHandler()
    ch.setLevel(console_level)
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    if log_cfg.get("log_to_file", True):
        try:
            log_file = resolve_path(log_cfg.get("log_file", "logs/modelguard.log"))
            log_file.parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setLevel(level)
            fh.setFormatter(fmt)
            logger.addHandler(fh)
        except OSError:
            pass  # read-only file systems (e.g. some cloud hosts)
    return logger


# ─────────────────────────────────────────────────────────────
#  DATA HELPERS
# ─────────────────────────────────────────────────────────────

def normalise_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert pandas 2/3 extension dtypes (StringDtype, Int64, Float64,
    Arrow …) into plain numpy / object dtypes that scikit-learn and
    SciPy handle reliably.
    """
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            df[col] = s.astype(object).map(lambda v: v if pd.isna(v) else str(v))
        elif pd.api.types.is_numeric_dtype(s):
            if s.isna().any():
                df[col] = pd.to_numeric(s, errors="coerce").astype("float64")
            else:
                df[col] = s.to_numpy(dtype="float64" if pd.api.types.is_float_dtype(s) else "int64")
        else:
            df[col] = s.astype(object).where(s.notna(), None)
            df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    return df


def read_csv_safe(source) -> pd.DataFrame:
    """Read a CSV from a path, bytes or file-like object with friendly errors."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    try:
        df = pd.read_csv(source)
    except pd.errors.EmptyDataError:
        raise ValueError("The CSV file is empty.")
    except UnicodeDecodeError:
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source, encoding="latin-1")
    if df.shape[1] < 2:
        # maybe ';' or tab separated (Excel exports in many regions)
        if hasattr(source, "seek"):
            source.seek(0)
        try:
            df2 = pd.read_csv(source, sep=None, engine="python")
            if df2.shape[1] >= 2:
                df = df2
        except Exception:
            pass
    if df.shape[1] < 2:
        raise ValueError("The CSV must have at least 2 columns (did you use a ';' separator?).")
    if df.empty:
        raise ValueError("The CSV has a header but no rows.")
    return normalise_dtypes(df)


def is_numeric_series(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)


def get_numeric_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if is_numeric_series(df[c])]


def get_categorical_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if not is_numeric_series(df[c])]


def validate_dataframe(df: pd.DataFrame, required_cols: list = None) -> tuple:
    if df is None or df.empty:
        return False, "DataFrame is empty or None."
    if required_cols:
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            return False, f"Missing required columns: {missing}"
    return True, "OK"


def split_into_batches(df: pd.DataFrame, n_batches: int = 5) -> list:
    """Split production data into n consecutive, roughly equal batches."""
    n_batches = int(max(1, min(n_batches, len(df))))
    idx_chunks = np.array_split(np.arange(len(df)), n_batches)
    return [df.iloc[ix].reset_index(drop=True) for ix in idx_chunks if len(ix)]


def timestamp_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator == 0 or denominator is None:
        return default
    return numerator / denominator


def clean_float(v, ndigits: int = 4):
    """Round and convert NaN/inf → None so JSON never breaks."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(f) or math.isinf(f):
        return None
    return round(f, ndigits)


def to_native(obj):
    """Recursively convert numpy / pandas objects into JSON-safe Python types."""
    if isinstance(obj, dict):
        return {str(k): to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_native(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return clean_float(obj, 6)
    if isinstance(obj, np.ndarray):
        return to_native(obj.tolist())
    if obj is pd.NA or obj is pd.NaT:
        return None
    return obj


def summarize_dataframe(df: pd.DataFrame) -> dict:
    return {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "numeric_cols": get_numeric_columns(df),
        "categorical_cols": get_categorical_columns(df),
        "missing_values": int(df.isnull().sum().sum()),
        "missing_pct": round(float(df.isnull().mean().mean() * 100), 2) if len(df) else 0.0,
    }
