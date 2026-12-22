"""
ModelGuard AI - Data Quality Module
====================================
Checks incoming production data BEFORE it is trusted:
  • schema      – columns missing / extra compared to training
  • missing     – % of empty cells per column
  • unseen      – categories never seen during training (e.g. a new city)
  • range       – numeric values outside the training min–max
  • duplicates  – repeated rows
Produces a 0–1 quality score and a list of human-readable issues.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from utils.helpers import is_numeric_series, load_config, setup_logger, timestamp_now

logger = setup_logger("DataQuality")


@dataclass
class ColumnQuality:
    column: str
    dtype: str
    missing_count: int
    missing_pct: float
    unseen_categories: list = field(default_factory=list)
    unseen_pct: float = 0.0
    out_of_range_pct: float = 0.0
    train_min: float = None
    train_max: float = None
    issue: bool = False


@dataclass
class DataQualityReport:
    timestamp: str
    rows: int
    columns: int
    missing_columns: list = field(default_factory=list)
    extra_columns: list = field(default_factory=list)
    duplicate_rows: int = 0
    total_missing_pct: float = 0.0
    column_results: list = field(default_factory=list)
    issues: list = field(default_factory=list)
    quality_score: float = 1.0          # 1 = perfect, 0 = unusable

    @property
    def has_issues(self) -> bool:
        return bool(self.issues)

    def to_dict(self) -> dict:
        return {
            "timestamp": self.timestamp,
            "rows": self.rows,
            "columns": self.columns,
            "missing_columns": self.missing_columns,
            "extra_columns": self.extra_columns,
            "duplicate_rows": self.duplicate_rows,
            "total_missing_pct": round(self.total_missing_pct, 2),
            "quality_score": round(self.quality_score, 4),
            "issues": self.issues,
            "column_results": [{
                "column": c.column, "dtype": c.dtype,
                "missing_count": c.missing_count, "missing_pct": round(c.missing_pct, 2),
                "unseen_categories": c.unseen_categories[:10],
                "unseen_pct": round(c.unseen_pct, 2),
                "out_of_range_pct": round(c.out_of_range_pct, 2),
                "train_min": c.train_min, "train_max": c.train_max,
                "issue": c.issue,
            } for c in self.column_results],
        }


class DataQualityChecker:
    def __init__(self, reference_df: pd.DataFrame, config: dict = None,
                 ignore_cols: list = None):
        config = config or load_config()
        dq = config.get("monitoring", {}).get("data_quality", {})
        self.max_missing_pct = float(dq.get("max_missing_pct", 5.0))
        self.max_oor_pct = float(dq.get("max_out_of_range_pct", 5.0))
        self.ignore = set(ignore_cols or [])
        self.reference = reference_df
        self.ref_cols = [c for c in reference_df.columns if c not in self.ignore]

    def check(self, df: pd.DataFrame) -> DataQualityReport:
        issues = []
        missing_cols = [c for c in self.ref_cols if c not in df.columns]
        extra_cols = [c for c in df.columns if c not in self.reference.columns
                      and c not in self.ignore]
        if missing_cols:
            issues.append(f"Columns missing from production data: {', '.join(missing_cols)}")
        if extra_cols:
            issues.append(f"Unexpected new columns (ignored): {', '.join(extra_cols)}")

        dups = int(df.duplicated().sum())
        if dups > 0.05 * len(df):
            issues.append(f"{dups} duplicate rows ({dups / len(df):.1%} of the batch)")

        col_results = []
        penalties = []
        for col in [c for c in self.ref_cols if c in df.columns]:
            ref, cur = self.reference[col], df[col]
            miss = int(cur.isna().sum())
            miss_pct = 100.0 * miss / max(len(cur), 1)
            cq = ColumnQuality(column=col, dtype="numeric" if is_numeric_series(ref)
                               else "categorical", missing_count=miss, missing_pct=miss_pct)

            if cq.dtype == "numeric":
                cur_num = pd.to_numeric(cur, errors="coerce")
                bad_type = int(cur_num.isna().sum() - miss)
                if bad_type > 0:
                    issues.append(f"'{col}': {bad_type} non-numeric values found")
                lo, hi = float(ref.min()), float(ref.max())
                cq.train_min, cq.train_max = round(lo, 4), round(hi, 4)
                valid = cur_num.dropna()
                if len(valid):
                    span = (hi - lo) or 1.0
                    tol = 0.01 * span
                    oor = ((valid < lo - tol) | (valid > hi + tol)).mean() * 100
                    cq.out_of_range_pct = float(oor)
            else:
                known = set(ref.dropna().astype(str))
                cur_s = cur.dropna().astype(str)
                unseen_mask = ~cur_s.isin(known)
                cq.unseen_categories = sorted(cur_s[unseen_mask].unique().tolist())
                cq.unseen_pct = float(100.0 * unseen_mask.mean()) if len(cur_s) else 0.0

            if miss_pct > self.max_missing_pct:
                cq.issue = True
                issues.append(f"'{col}' has {miss_pct:.1f}% missing values "
                              f"(limit {self.max_missing_pct:.0f}%)")
            if cq.out_of_range_pct > self.max_oor_pct:
                cq.issue = True
                issues.append(f"'{col}': {cq.out_of_range_pct:.1f}% of values are outside the "
                              f"training range [{cq.train_min}, {cq.train_max}]")
            if cq.unseen_categories:
                cq.issue = True
                issues.append(f"'{col}' has new categories never seen in training: "
                              f"{', '.join(cq.unseen_categories[:5])}")
            penalties.append(min(1.0, (miss_pct + cq.out_of_range_pct + cq.unseen_pct) / 50.0))
            col_results.append(cq)

        total_missing = float(df.isna().mean().mean() * 100) if len(df) else 0.0
        # each issue costs 6 points, plus the average per-column damage,
        # plus a heavy penalty for columns that disappeared entirely
        score = 1.0 - (float(np.mean(penalties)) if penalties else 0.0)
        score -= 0.06 * len(issues)
        score -= 0.6 * (len(missing_cols) / max(len(self.ref_cols), 1))
        score = float(np.clip(score, 0.0, 1.0))

        report = DataQualityReport(
            timestamp=timestamp_now(), rows=int(len(df)), columns=int(df.shape[1]),
            missing_columns=missing_cols, extra_columns=extra_cols, duplicate_rows=dups,
            total_missing_pct=total_missing, column_results=col_results,
            issues=issues, quality_score=score,
        )
        logger.info(f"Data quality score={score:.3f}, issues={len(issues)}")
        return report
