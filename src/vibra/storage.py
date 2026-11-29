"""Tables for features, predictions, drift and environment.

The same schema runs on SQLite (demo without Docker) and on TimescaleDB, where
docker/timescaledb/init.sql turns each table into a hypertable on `ts`.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime

from vibra.edge.features import FEATURE_NAMES

COLUMNS = {
    "features": ["ts", "machine", "rpm", "load", *FEATURE_NAMES],
    "predictions": ["ts", "machine", "anomaly_score", "health", "is_anomaly", "cause", "cause_prob",
                    "hours_to_alarm"],
    "drift": ["ts", "machine", "max_psi", "top_feature", "drifted"],
    "environment": ["ts", "zone", "occupied", "noise_dba", "lux", "temp_c", "humidity_pct", "lex_8h", "status",
                    "noise_status", "light_status", "climate_status"],
}

_TEXT = {"machine", "cause", "top_feature", "zone", "status", "noise_status", "light_status",
         "climate_status"}
_BOOL = {"is_anomaly", "drifted", "occupied"}


def _type(col: str, postgres: bool) -> str:
    if col == "ts":
        return "TIMESTAMPTZ NOT NULL" if postgres else "TEXT NOT NULL"
    if col in _TEXT:
        return "TEXT"
    if col in _BOOL:
        return "BOOLEAN"
    return "DOUBLE PRECISION" if postgres else "REAL"


def schema_sql(postgres: bool = False) -> str:
    stmts = []
    for table, cols in COLUMNS.items():
        body = ",\n  ".join(f"{c} {_type(c, postgres)}" for c in cols)
        stmts.append(f"CREATE TABLE IF NOT EXISTS {table} (\n  {body}\n);")
    return "\n".join(stmts)


def row(table: str, record: dict) -> tuple:
    flat = {**record, **record.get("features", {})}
    return tuple(flat.get(c) for c in COLUMNS[table])


class Store:
    """Thin writer over a DB-API connection (sqlite3 or psycopg)."""

    def __init__(self, conn, postgres: bool = False):
        self.conn = conn
        self.postgres = postgres
        self.ph = "%s" if postgres else "?"
        if not postgres:
            conn.executescript(schema_sql(False))

    @classmethod
    def sqlite(cls, path: str) -> "Store":
        return cls(sqlite3.connect(path))

    def insert(self, table: str, records: list[dict]) -> None:
        if not records:
            return
        cols = COLUMNS[table]
        sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join([self.ph] * len(cols))})"
        cur = self.conn.cursor()
        rows = [row(table, r) for r in records]
        if self.postgres:  # ISO strings -> datetime, so the driver sends real timestamps
            rows = [(datetime.fromisoformat(r[0]), *r[1:]) for r in rows]
        cur.executemany(sql, rows)
        self.conn.commit()
