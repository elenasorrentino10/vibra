"""The two halves of the system, shared by the demo and by the Docker stack.

EdgeNode runs where the sensor is: simulate (later: read) a window, compute the
features, run the level 1 model, build the message to send over MQTT.

CloudProcessor runs on the server: names the cause, estimates the hours left,
watches for drift and evaluates operator well-being.
"""

from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime

import numpy as np

from vibra.edge.features import FEATURE_NAMES, extract
from vibra.models.runtime import AnomalyModel, CauseModel
from vibra.models.trend import ALARM_HEALTH, hours_to_alarm
from vibra.monitor import drift
from vibra.sim import environment, scenario
from vibra.sim.motor import OperatingPoint, simulate_window
from vibra.wellbeing import rules

TREND_WINDOW_H = 3.0
DRIFT_WINDOW = 96  # windows compared with the reference (8 h at the demo step of 5 min)
CONFIRM_WINDOWS = 3  # alarm when the median of the last 3 health values is below the line
CAUSE_MIN_PROB = 0.5
SAME_LOAD = 0.05  # trend and drift use only windows taken at the current load


class EdgeNode:
    def __init__(self, models_dir: str, seed: int = 0):
        self.anomaly = AnomalyModel(models_dir)
        self.rng = np.random.default_rng(seed)

    def measure(self, machine: str, hour: float, ts: datetime) -> dict | None:
        st = scenario.machine_state(machine, hour)
        if not st.running:
            return None
        op = OperatingPoint(st.load)
        x = simulate_window(st.fault, st.severity, op, self.rng)
        feats = extract(x, op.rpm)
        score = float(self.anomaly.score(feats)[0])
        return {
            "ts": ts.isoformat(),
            "machine": machine,
            "rpm": op.rpm,
            "load": op.load,
            "features": dict(zip(FEATURE_NAMES, map(float, feats))),
            "anomaly_score": score,
            "health": float(self.anomaly.health(np.array([score]), op.load)[0]),
            # ground truth from the simulator, kept apart and never used by the models
            "sim_truth": {"fault": st.fault, "severity": st.severity},
        }

    def environment(self, hour: float, ts: datetime) -> dict:
        r = environment.sample(hour, scenario.line_activity(hour), self.rng, scenario.lamp_fault(hour))
        return {"ts": ts.isoformat(), "zone": scenario.ZONE, "occupied": environment.on_shift(hour), **r.__dict__}


class CloudProcessor:
    def __init__(self, models_dir: str, thresholds: rules.Thresholds = rules.Thresholds()):
        self.cause = CauseModel(models_dir)
        self.reference = self.cause.card["drift_reference"]
        self.th = thresholds
        # per machine: (hour, health, load, features)
        self.history: dict[str, deque] = defaultdict(lambda: deque(maxlen=1000))
        self.noise: deque = deque(maxlen=288)

    def process_machine(self, msg: dict, hour: float) -> tuple[dict, dict | None]:
        m, load, health = msg["machine"], msg["load"], msg["health"]
        feats = np.array([msg["features"][k] for k in FEATURE_NAMES], dtype=np.float32)
        hist = self.history[m]
        hist.append((hour, health, load, feats))
        # a load change moves the health index and the features without any fault,
        # so trend and drift look only at windows taken at the current load
        same = [p for p in hist if abs(p[2] - load) < SAME_LOAD]

        recent = np.array([(p[0], p[1]) for p in same if p[0] >= hour - TREND_WINDOW_H])
        hta = hours_to_alarm(recent[:, 0], recent[:, 1])
        last = [p[1] for p in list(hist)[-CONFIRM_WINDOWS:]]
        is_anomaly = len(last) == CONFIRM_WINDOWS and float(np.median(last)) < ALARM_HEALTH

        cause, prob = "none", 0.0
        if is_anomaly:
            last_feats = np.vstack([p[3] for p in list(hist)[-CONFIRM_WINDOWS:]])
            proba = self.cause.predict_proba(last_feats).mean(axis=0)
            i = int(np.argmax(proba))
            cause, prob = self.cause.classes[i], float(proba[i])
            if cause == "normal" or prob < CAUSE_MIN_PROB:
                cause = "unknown"  # anomalous, but not like any fault seen in training

        pred = {
            "ts": msg["ts"],
            "machine": m,
            "anomaly_score": msg["anomaly_score"],
            "health": health,
            "is_anomaly": bool(is_anomaly),
            "cause": cause,
            "cause_prob": prob,
            "hours_to_alarm": hta,
        }
        drift_row = None
        unseen = min(abs(float(k) - load) for k in self.reference) > drift.LOAD_TOLERANCE
        # PSI needs DRIFT_WINDOW windows; an operating point never seen in training
        # is reported at once, with the PSI of the windows available so far
        if len(same) >= DRIFT_WINDOW or (unseen and len(same) >= 12):
            rep = drift.report(self.reference, np.vstack([p[3] for p in same[-DRIFT_WINDOW:]]), load)
            drift_row = {
                "ts": msg["ts"],
                "machine": m,
                "max_psi": rep["max_psi"],
                "top_feature": rep["top_feature"],
                "drifted": bool(rep["drifted"]),
            }
        return pred, drift_row

    def process_env(self, msg: dict, step_h: float) -> dict:
        self.noise.append(msg["noise_dba"])
        steps_8h = int(round(8 / step_h))
        window = list(self.noise)[-steps_8h:]
        # LEX,8h over the last 8 hours; missing time at the start counts as silence
        lex = rules.lex_8h(np.array(window), step_h)
        st = rules.evaluate(lex, msg["lux"], msg["temp_c"], msg["humidity_pct"], self.th,
                            occupied=msg.get("occupied", True))
        return {**msg, "lex_8h": lex, "status": st["overall"], "noise_status": st["noise"],
                "light_status": st["light"], "climate_status": rules.worst(st["temperature"], st["humidity"])}
