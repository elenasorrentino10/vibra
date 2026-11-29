"""Smoke test of the running Docker stack (used in CI, works locally too).

Checks that data reached TimescaleDB through MQTT, that every Grafana panel query
runs without errors and returns rows, and that MLflow holds both registered models.
    python scripts/check_stack.py
"""

import json
import sys
import urllib.request
from pathlib import Path

GRAFANA = "http://localhost:3000"
MLFLOW = "http://localhost:5000"
DASHBOARD = Path(__file__).resolve().parents[1] / "docker" / "grafana" / "dashboards" / "vibra.json"


def call(url, body=None):
    req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.load(r)


def main() -> int:
    failures = []
    dash = json.loads(DASHBOARD.read_text(encoding="utf-8"))
    for p in dash["panels"]:
        t = p["targets"][0]
        body = {"from": "now-1h", "to": "now",
                "queries": [{"refId": "A", "datasource": t["datasource"], "rawSql": t["rawSql"],
                             "format": t["format"], "rawQuery": True, "editorMode": "code"}]}
        try:
            res = call(f"{GRAFANA}/api/ds/query", body)["results"]["A"]
            rows = sum(len(f["data"]["values"][0]) if f["data"]["values"] else 0 for f in res.get("frames", []))
            ok = "error" not in res and rows > 0
            print(f"{'ok ' if ok else 'FAIL'} {p['title']}: {rows} rows {res.get('error', '')}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"FAIL {p['title']}: {e}")
        if not ok:
            failures.append(p["title"])

    models = call(f"{MLFLOW}/api/2.0/mlflow/registered-models/search").get("registered_models", [])
    names = {m["name"] for m in models}
    print("registered models:", sorted(names))
    if not {"vibra-anomaly", "vibra-classifier"} <= names:
        failures.append("mlflow registry")
    print("FAILED:" if failures else "all checks passed", ", ".join(failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
