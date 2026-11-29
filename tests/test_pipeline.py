import json
import sqlite3

from vibra import demo
from vibra.ingest.subscriber import Ingestor
from vibra.storage import COLUMNS, Store, schema_sql


def test_demo_runs_end_to_end(models_dir, tmp_path):
    s = demo.main(["--models", str(models_dir), "--out", str(tmp_path), "--hours", "12", "--no-plot"])
    con = sqlite3.connect(tmp_path / "vibra.db")
    n = {t: con.execute(f"select count(*) from {t}").fetchone()[0] for t in COLUMNS}
    assert n["features"] == n["predictions"] > 0
    assert n["environment"] == 12 * 12
    assert set(s) == {"press-01", "pump-02", "fan-03", "line-a"}
    # the bearing defect on pump-02 starts at hour 6 and must be caught within the half day
    assert s["pump-02"]["first_alarm"] is not None


def test_postgres_schema_uses_timestamps():
    sql = schema_sql(postgres=True)
    assert "ts TIMESTAMPTZ NOT NULL" in sql and "CREATE TABLE IF NOT EXISTS predictions" in sql


def test_ingestor_handles_mqtt_payloads(models_dir, tmp_path):
    from datetime import datetime, timezone

    from vibra.pipeline import EdgeNode

    store = Store.sqlite(str(tmp_path / "x.db"))
    ing = Ingestor(str(models_dir), store, step_h=5 / 60)
    edge = EdgeNode(str(models_dir))
    ts = datetime(2026, 1, 1, 10, tzinfo=timezone.utc)
    for k in range(3):
        msg = edge.measure("pump-02", 10 + k / 12, ts)
        msg["sim_hour"] = 10 + k / 12
        ing.handle("vibra/plant-1/pump-02/telemetry", json.dumps(msg).encode())
    env = edge.environment(10.0, ts)
    env["sim_hour"] = 10.0
    ing.handle("vibra/plant-1/line-a/environment", json.dumps(env).encode())
    ing.handle("vibra/plant-1/pump-02/telemetry", b"not json")  # ignored, not fatal
    con = store.conn
    assert con.execute("select count(*) from predictions").fetchone()[0] == 3
    assert con.execute("select count(*) from environment").fetchone()[0] == 1
