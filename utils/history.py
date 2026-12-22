"""
ModelGuard AI - Run History (SQLite)
=====================================
Every monitoring run is saved so you can compare today's model health
with last week's. Uses Python's built-in sqlite3 – no database server
to install.
"""

import json
import sqlite3
from contextlib import closing

from utils.helpers import load_config, resolve_path


class RunHistory:
    def __init__(self, db_path: str = None, config: dict = None):
        config = config or load_config()
        self.db_path = resolve_path(db_path or config["storage"]["history_db"])
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    def _conn(self):
        return closing(sqlite3.connect(self.db_path))

    def _init(self):
        with self._conn() as c, c:
            c.execute("""
                CREATE TABLE IF NOT EXISTS runs (
                    run_id        TEXT PRIMARY KEY,
                    created_at    TEXT NOT NULL,
                    train_name    TEXT,
                    prod_name     TEXT,
                    model_name    TEXT,
                    target_col    TEXT,
                    sensitive_col TEXT,
                    n_batches     INTEGER,
                    health_score  REAL,
                    health_status TEXT,
                    total_alerts  INTEGER,
                    critical      INTEGER,
                    drift_batches INTEGER,
                    bias_batches  INTEGER,
                    last_accuracy REAL,
                    payload       TEXT NOT NULL
                )""")

    def save(self, result: dict) -> None:
        s, m = result["summary"], result["meta"]
        with self._conn() as c, c:
            c.execute(
                "INSERT OR REPLACE INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (result["run_id"], result["created_at"], m.get("train_name"),
                 m.get("prod_name"), result["model"].get("name"), m.get("target_col"),
                 m.get("sensitive_feat"), s["n_batches"], s["health_score"],
                 s["health_status"], s["total_alerts"], s["critical_alerts"],
                 s["n_drift_alerts"], s["n_bias_alerts"], s["last_accuracy"],
                 json.dumps(result)))

    def list(self, limit: int = 50) -> list:
        with self._conn() as c:
            c.row_factory = sqlite3.Row
            rows = c.execute("SELECT * FROM runs ORDER BY created_at DESC LIMIT ?",
                             (int(limit),)).fetchall()
        return [{k: r[k] for k in r.keys() if k != "payload"} for r in rows]

    def get(self, run_id: str):
        with self._conn() as c:
            row = c.execute("SELECT payload FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def delete(self, run_id: str) -> bool:
        with self._conn() as c, c:
            cur = c.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
        return cur.rowcount > 0

    def clear(self) -> None:
        with self._conn() as c, c:
            c.execute("DELETE FROM runs")
