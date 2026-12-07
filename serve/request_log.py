"""
request_log.py - SQLite log of every online prediction (inputs, output, version, latency).

One row per /predict call. monitor.py reads it to check drift and latency.
SQLite needs no server, survives restarts (on a Docker volume) and can be
queried with plain SQL.
"""
from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS requests (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp_utc   TEXT NOT NULL,
    model_version   TEXT NOT NULL,
    product_key     INTEGER,
    cat_edition     INTEGER,
    weeks_out       INTEGER,
    probability     REAL,
    prediction      INTEGER,
    latency_ms      REAL,
    request_json    TEXT,      -- the raw validated request body
    features_json   TEXT       -- the engineered features the model saw (last week)
)"""


class RequestLog:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as c:
            c.execute(SCHEMA)

    def _connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def write(self, *, model_version, product_key, cat_edition, weeks_out, probability,
              prediction, latency_ms, request: dict, features: dict) -> None:
        row = (datetime.now(timezone.utc).isoformat(timespec="milliseconds"), model_version,
               product_key, cat_edition, weeks_out, float(probability), int(bool(prediction)),
               round(float(latency_ms), 2), json.dumps(request), json.dumps(features, default=float))
        with self._lock, self._connect() as c:
            c.execute("INSERT INTO requests (timestamp_utc, model_version, product_key, cat_edition, "
                      "weeks_out, probability, prediction, latency_ms, request_json, features_json) "
                      "VALUES (?,?,?,?,?,?,?,?,?,?)", row)

    def latency_stats(self, last_n: int = 10000) -> dict:
        with self._connect() as c:
            lat = [r[0] for r in c.execute(
                "SELECT latency_ms FROM requests ORDER BY id DESC LIMIT ?", (last_n,))]
            total = c.execute("SELECT COUNT(*) FROM requests").fetchone()[0]
        if not lat:
            return {"requests_logged": 0}
        lat.sort()
        pct = lambda q: lat[min(len(lat) - 1, int(q * len(lat)))]
        return {"requests_logged": total, "window": len(lat),
                "latency_ms_p50": pct(0.50), "latency_ms_p95": pct(0.95), "latency_ms_max": lat[-1]}
