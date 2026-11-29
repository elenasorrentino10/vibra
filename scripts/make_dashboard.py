"""Generate the Grafana dashboard (docker/grafana/dashboards/vibra.json).

Kept as code so the SQL queries are readable and reviewed together with the schema.
    python scripts/make_dashboard.py
"""

import json
from pathlib import Path

DS = {"type": "grafana-postgresql-datasource", "uid": "vibra-db"}
OUT = Path(__file__).resolve().parents[1] / "docker" / "grafana" / "dashboards" / "vibra.json"


def target(sql: str, fmt: str = "time_series") -> dict:
    return {"refId": "A", "datasource": DS, "editorMode": "code", "rawQuery": True, "rawSql": sql.strip(),
            "format": fmt}


def panel(pid, title, kind, sql, x, y, w, h, fmt="time_series", desc="", **extra):
    p = {"id": pid, "type": kind, "title": title, "description": desc, "datasource": DS,
         "gridPos": {"x": x, "y": y, "w": w, "h": h}, "targets": [target(sql, fmt)]}
    p.update(extra)
    return p


def thresholds(*steps):
    return {"mode": "absolute", "steps": [{"color": c, "value": v} for v, c in steps]}


HEALTH = """
SELECT ts AS "time", machine AS metric, health AS value
FROM predictions WHERE $__timeFilter(ts) ORDER BY 1
"""
STATUS = """
SELECT DISTINCT ON (machine)
  machine, round(health::numeric, 0) AS health, is_anomaly AS alarm,
  cause, round(cause_prob::numeric, 2) AS confidence,
  round(hours_to_alarm::numeric, 1) AS hours_to_alarm
FROM predictions ORDER BY machine, ts DESC
"""
DRIFT = """
SELECT ts AS "time", machine AS metric, max_psi AS value
FROM drift WHERE $__timeFilter(ts) ORDER BY 1
"""
DRIFT_NOW = """
SELECT DISTINCT ON (machine) machine, round(max_psi::numeric, 2) AS max_psi, top_feature, drifted
FROM drift ORDER BY machine, ts DESC
"""
NOISE = """
SELECT ts AS "time", noise_dba AS "noise dB(A)", lex_8h AS "LEX,8h"
FROM environment WHERE $__timeFilter(ts) ORDER BY 1
"""
LIGHT = """
SELECT ts AS "time", lux AS "light (lux)"
FROM environment WHERE $__timeFilter(ts) ORDER BY 1
"""
CLIMATE = """
SELECT ts AS "time", temp_c AS "temperature (°C)", humidity_pct AS "humidity (%)"
FROM environment WHERE $__timeFilter(ts) ORDER BY 1
"""
WELLBEING_NOW = """
SELECT zone, occupied, round(lex_8h::numeric, 1) AS lex_8h, noise_status, light_status, climate_status, status
FROM environment ORDER BY ts DESC LIMIT 1
"""

line = {"custom": {"lineWidth": 2, "pointSize": 3, "showPoints": "never", "spanNulls": False}}

panels = [
    panel(1, "Machine health (level 1, edge)", "timeseries", HEALTH, 0, 0, 16, 9,
          desc="100 = typical healthy behaviour at this load, 50 = alarm line.",
          fieldConfig={"defaults": {**line, "min": 0, "max": 100,
                                    "custom": {**line["custom"], "thresholdsStyle": {"mode": "dashed"}},
                                    "thresholds": thresholds((None, "red"), (50, "transparent"))},
                       "overrides": []}),
    panel(2, "Now: alarm, cause (level 2, cloud), hours left", "table", STATUS, 16, 0, 8, 9, fmt="table",
          desc="Cause is named only for confirmed alarms. 'unknown' = abnormal, but unlike any fault in "
               "training. Hours left: linear trend, shown only when the decline is clear.",
          fieldConfig={"defaults": {}, "overrides": [
              {"matcher": {"id": "byName", "options": "health"},
               "properties": [{"id": "custom.cellOptions", "value": {"type": "color-background"}},
                              {"id": "thresholds",
                               "value": thresholds((None, "red"), (50, "orange"), (80, "green"))}]}]}),
    panel(3, "Data drift (max PSI vs healthy training data at the same load)", "timeseries", DRIFT,
          0, 9, 16, 8, desc="Above 0.25: the data no longer looks like the training data. "
                            "Either a developing fault or a new operating condition: retraining candidate.",
          fieldConfig={"defaults": {**line, "custom": {**line["custom"],
                                                       "scaleDistribution": {"type": "log", "log": 10},
                                                       "thresholdsStyle": {"mode": "dashed"}},
                                    "thresholds": thresholds((None, "transparent"), (0.25, "orange"))},
                       "overrides": []}),
    panel(4, "Now: drift per machine", "table", DRIFT_NOW, 16, 9, 8, 8, fmt="table"),
    panel(5, "Operator well-being: noise", "timeseries", NOISE, 0, 17, 8, 8,
          desc="EU 2003/10/EC action values on daily exposure LEX,8h: 80 and 85 dB(A).",
          fieldConfig={"defaults": {**line, "unit": "dB",
                                    "custom": {**line["custom"], "thresholdsStyle": {"mode": "dashed"}},
                                    "thresholds": thresholds((None, "transparent"), (80, "orange"),
                                                             (85, "red"))},
                       "overrides": []}),
    panel(6, "Operator well-being: light", "timeseries", LIGHT, 8, 17, 8, 8,
          desc="Default minimum 300 lux, configurable (check EN 12464-1 for the task).",
          fieldConfig={"defaults": {**line, "unit": "lux",
                                    "custom": {**line["custom"], "thresholdsStyle": {"mode": "dashed"}},
                                    "thresholds": thresholds((None, "orange"), (300, "transparent"))},
                       "overrides": []}),
    panel(7, "Operator well-being: climate", "timeseries", CLIMATE, 16, 17, 8, 8,
          fieldConfig={"defaults": line, "overrides": []}),
    panel(8, "Now: well-being on line A", "table", WELLBEING_NOW, 0, 25, 24, 4, fmt="table"),
]

dashboard = {
    "uid": "vibra",
    "title": "vibra · line A",
    "tags": ["vibra"],
    "timezone": "browser",
    "schemaVersion": 39,
    "version": 1,
    "refresh": "10s",
    "time": {"from": "now-10m", "to": "now"},
    "panels": panels,
}

if __name__ == "__main__":
    OUT.write_text(json.dumps(dashboard, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"written {OUT}")
