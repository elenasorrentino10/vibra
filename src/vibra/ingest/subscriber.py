"""Cloud side: MQTT -> level 2, trend, drift, well-being -> TimescaleDB."""

from __future__ import annotations

import json
import logging
import os
import time

from vibra.pipeline import CloudProcessor
from vibra.sim import scenario
from vibra.storage import COLUMNS, Store, schema_sql

log = logging.getLogger("vibra.ingest")


class Ingestor:
    def __init__(self, models_dir: str, store: Store, step_h: float):
        self.cloud = CloudProcessor(models_dir)
        self.store = store
        self.step_h = step_h

    def handle(self, topic: str, payload: bytes) -> None:
        try:
            msg = json.loads(payload)
        except (ValueError, UnicodeDecodeError):
            log.warning("dropping a message that is not JSON on %s", topic)
            return
        if topic.endswith("/telemetry"):
            pred, drift_row = self.cloud.process_machine(msg, msg["sim_hour"])
            self.store.insert("features", [msg])
            self.store.insert("predictions", [pred])
            if drift_row:
                self.store.insert("drift", [drift_row])
        elif topic.endswith("/environment"):
            self.store.insert("environment", [self.cloud.process_env(msg, self.step_h)])


def postgres_store(dsn: str) -> Store:
    import psycopg

    for attempt in range(60):
        try:
            conn = psycopg.connect(dsn, autocommit=False)
            break
        except psycopg.OperationalError as e:
            log.info("database not ready (%s), retry %d", str(e).strip(), attempt + 1)
            time.sleep(2)
    else:
        raise SystemExit("cannot reach the database")
    with conn.cursor() as cur:
        cur.execute("CREATE EXTENSION IF NOT EXISTS timescaledb")
        cur.execute(schema_sql(postgres=True))
        for table in COLUMNS:
            cur.execute(f"SELECT create_hypertable('{table}', 'ts', if_not_exists => TRUE)")
    conn.commit()
    return Store(conn, postgres=True)


def main() -> None:
    import paho.mqtt.client as mqtt

    from vibra.edge.publisher import connect

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    store = postgres_store(os.environ.get("VIBRA_DB_DSN", "postgresql://vibra:vibra@localhost:5432/vibra"))
    step_h = float(os.environ.get("VIBRA_STEP_MIN", scenario.STEP_MIN)) / 60
    ing = Ingestor(os.environ.get("VIBRA_MODELS_DIR", "models"), store, step_h)

    def on_connect(client, userdata, flags, reason_code, properties):
        client.subscribe([("vibra/+/+/telemetry", 1), ("vibra/+/+/environment", 1)])
        log.info("subscribed")

    def on_message(client, userdata, m: mqtt.MQTTMessage):
        try:
            ing.handle(m.topic, m.payload)
        except Exception:  # keep the service alive, log the bad message
            log.exception("failed to process a message on %s", m.topic)
            store.conn.rollback()

    connect(os.environ.get("MQTT_HOST", "localhost"), int(os.environ.get("MQTT_PORT", "1883")),
            "vibra-ingest", on_connect=on_connect, on_message=on_message)
    while True:
        time.sleep(3600)


if __name__ == "__main__":
    main()
