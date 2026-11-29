"""Edge node: simulate the line and publish over MQTT.

Time runs faster than real time (VIBRA_SPEEDUP, default 300: a simulated day in
under five minutes) so the dashboard shows the whole scenario quickly. Messages
carry the real wall-clock time, so Grafana plots them live, plus the simulated
hour, which the cloud side uses for trends.

Topics:
    vibra/<site>/<machine>/telemetry    features, level 1 score, health
    vibra/<site>/<zone>/environment     noise, light, temperature, humidity
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone

import paho.mqtt.client as mqtt

from vibra.pipeline import EdgeNode
from vibra.sim import scenario

log = logging.getLogger("vibra.edge")


def connect(host: str, port: int, client_id: str, on_connect=None, on_message=None) -> mqtt.Client:
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=client_id)
    client.on_connect, client.on_message = on_connect, on_message  # set before connecting
    for attempt in range(60):
        try:
            client.connect(host, port, keepalive=30)
            client.loop_start()
            return client
        except OSError as e:
            log.info("broker not ready (%s), retry %d", e, attempt + 1)
            time.sleep(2)
    raise SystemExit(f"cannot reach MQTT broker at {host}:{port}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    host = os.environ.get("MQTT_HOST", "localhost")
    port = int(os.environ.get("MQTT_PORT", "1883"))
    speedup = float(os.environ.get("VIBRA_SPEEDUP", "300"))
    step_min = float(os.environ.get("VIBRA_STEP_MIN", scenario.STEP_MIN))
    edge = EdgeNode(os.environ.get("VIBRA_MODELS_DIR", "models"))
    client = connect(host, port, "vibra-edge")

    interval = step_min * 60 / speedup
    log.info("publishing every %.2f s (one simulated step of %.0f min)", interval, step_min)
    sim_hour, nxt = 0.0, time.monotonic()
    while True:
        now = datetime.now(timezone.utc)
        day_hour = sim_hour % scenario.DURATION_H  # the scenario repeats every day
        for m in scenario.MACHINES:
            msg = edge.measure(m, day_hour, now)
            if msg is not None:
                msg["sim_hour"] = sim_hour
                client.publish(f"vibra/{scenario.SITE}/{m}/telemetry", json.dumps(msg), qos=1)
        env = edge.environment(day_hour, now)
        env["sim_hour"] = sim_hour
        client.publish(f"vibra/{scenario.SITE}/{scenario.ZONE}/environment", json.dumps(env), qos=1)
        sim_hour += step_min / 60
        nxt += interval
        time.sleep(max(0.0, nxt - time.monotonic()))


if __name__ == "__main__":
    main()
