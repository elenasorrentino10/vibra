"""The whole system in one process, without Docker, MQTT or a database server.

Runs the 24-hour demo scenario through the edge and cloud code, stores the
results in SQLite and draws a dashboard image.

    python -m vibra.demo            # trains the models first if they are missing
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

from vibra.models import train
from vibra.pipeline import CloudProcessor, EdgeNode
from vibra.sim import scenario
from vibra.storage import Store

START = datetime(2026, 3, 2, 0, 0, tzinfo=timezone.utc)  # a Monday, any date works


def run(models_dir: str, hours: float, step_min: float, seed: int = 0) -> dict[str, list[dict]]:
    edge, cloud = EdgeNode(models_dir, seed), CloudProcessor(models_dir)
    out: dict[str, list[dict]] = {"features": [], "predictions": [], "drift": [], "environment": []}
    step_h = step_min / 60
    for k in range(int(hours / step_h)):
        hour = k * step_h
        ts = START + timedelta(hours=hour)
        for m in scenario.MACHINES:
            msg = edge.measure(m, hour, ts)
            if msg is None:
                continue
            pred, drow = cloud.process_machine(msg, hour)
            out["features"].append(msg)
            out["predictions"].append({**pred, "truth": msg["sim_truth"]})
            if drow:
                out["drift"].append(drow)
        out["environment"].append(cloud.process_env(edge.environment(hour, ts), step_h))
    return out


def summary(res: dict[str, list[dict]]) -> dict:
    def first(rows, cond):
        for r in rows:
            if cond(r):
                return r["ts"][11:16]
        return None

    s = {}
    for m in scenario.MACHINES:
        p = [r for r in res["predictions"] if r["machine"] == m]
        d = [r for r in res["drift"] if r["machine"] == m]
        alarms = [r for r in p if r["is_anomaly"]]
        causes = {}
        for r in alarms:
            causes[r["cause"]] = causes.get(r["cause"], 0) + 1
        s[m] = {
            "windows": len(p),
            "alarm_windows": len(alarms),
            "first_alarm": first(p, lambda r: r["is_anomaly"]),
            "first_hours_to_alarm_estimate": first(p, lambda r: r["hours_to_alarm"] is not None),
            "causes_named": causes,
            "first_drift": first(d, lambda r: r["drifted"]),
        }
    env = res["environment"]
    s["line-a"] = {
        "max_lex_8h": round(max(r["lex_8h"] for r in env), 1),
        "first_light_warning": first(env, lambda r: r["light_status"] != "ok"),
        "first_noise_warning": first(env, lambda r: r["noise_status"] != "ok"),
    }
    return s


def plot(res: dict[str, list[dict]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    def series(rows, key, **flt):
        rows = [r for r in rows if all(r.get(k) == v for k, v in flt.items())]
        t = [datetime.fromisoformat(r["ts"]) for r in rows]
        return t, [np.nan if r[key] is None else r[key] for r in rows]

    colors = {"press-01": "#2a9d8f", "pump-02": "#e76f51", "fan-03": "#457b9d"}
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(4, 1, figsize=(10, 10), sharex=True, constrained_layout=True)
    fig.suptitle("vibra demo: one simulated day on line A", fontsize=12, fontweight="bold")

    for m, c in colors.items():
        t, h = series(res["predictions"], "health", machine=m)
        ax[0].plot(t, h, ".", ms=2, color=c, alpha=0.25)
        smooth = [np.median(h[max(0, i - 5):i + 1]) for i in range(len(h))]  # 30 min median
        ax[0].plot(t, smooth, color=c, lw=1.8, label=m)
    ax[0].axhline(50, color="0.3", ls="--", lw=1)
    ax[0].text(START, 52, "alarm line", color="0.3", fontsize=8)
    ax[0].set_ylabel("health index")
    ax[0].set_ylim(-2, 105)
    ax[0].legend(loc="lower left", ncol=3, frameon=False)
    ax[0].set_title("Level 1 (edge): health per machine, dots = single windows, line = 30 min median",
                    loc="left")

    causes = ["none", "unknown", *[c for c in ("imbalance", "misalignment", "outer_race", "inner_race")]]
    for j, (m, c) in enumerate(colors.items()):
        rows = [r for r in res["predictions"] if r["machine"] == m and r["is_anomaly"]]
        ax[1].scatter([datetime.fromisoformat(r["ts"]) for r in rows],
                      [causes.index(r["cause"]) + (j - 1) * 0.18 for r in rows],
                      s=9, color=c, label=m)
    ax[1].set_yticks(range(1, len(causes)), causes[1:])
    ax[1].set_ylim(0.5, len(causes) - 0.5)
    ax[1].set_title("Level 2 (cloud): cause named for each confirmed alarm", loc="left")

    for m, c in colors.items():
        ax[2].plot(*series(res["drift"], "max_psi", machine=m), color=c, lw=1.8, label=m)
    ax[2].axhline(0.25, color="0.3", ls="--", lw=1)
    ax[2].text(START, 0.28, "drift alert", color="0.3", fontsize=8)
    ax[2].set_ylabel("max PSI")
    ax[2].set_yscale("log")
    ax[2].set_ylim(0.02, 30)
    ax[2].set_title("Data drift against healthy training data at the same load (PSI, last 8 h)", loc="left")
    for r in res["drift"]:
        if r["machine"] == "fan-03" and r["top_feature"] == "load":
            ax[2].annotate("fan-03: load never seen in training", (datetime.fromisoformat(r["ts"]), r["max_psi"]),
                           xytext=(-220, -8), textcoords="offset points", fontsize=8,
                           arrowprops={"arrowstyle": "->", "color": "0.4"})
            break

    t, noise = series(res["environment"], "noise_dba")
    _, lex = series(res["environment"], "lex_8h")
    _, lux = series(res["environment"], "lux")
    ax[3].plot(t, noise, color="#6d597a", lw=1, label="noise dB(A)")
    ax[3].plot(t, lex, color="#6d597a", lw=2, ls=":", label="LEX,8h")
    ax[3].axhline(80, color="#bc4749", ls="--", lw=1)
    ax[3].set_ylabel("dB(A)")
    ax3b = ax[3].twinx()
    ax3b.plot(t, lux, color="#e9c46a", lw=1.5, label="light (lux)")
    ax3b.axhline(300, color="#e9c46a", ls="--", lw=1)
    ax3b.set_ylabel("lux")
    ax3b.spines["top"].set_visible(False)
    h1, l1 = ax[3].get_legend_handles_labels()
    h2, l2 = ax3b.get_legend_handles_labels()
    ax[3].legend(h1 + h2, l1 + l2, loc="upper left", ncol=3, frameon=False)
    ax[3].set_title("Operator well-being: noise (action value 80 dB(A)) and light (300 lux)", loc="left")
    ax[3].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax[3].set_xlabel("simulated time of day")
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="models")
    ap.add_argument("--out", default="demo_out")
    ap.add_argument("--hours", type=float, default=scenario.DURATION_H)
    ap.add_argument("--step-min", type=float, default=scenario.STEP_MIN)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args(argv)

    if not (Path(args.models) / "model_card.json").exists():
        print("no models found, training them first")
        train.main(["--out", args.models])

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = run(args.models, args.hours, args.step_min, args.seed)
    db = out / "vibra.db"
    db.unlink(missing_ok=True)
    store = Store.sqlite(str(db))
    for table, rows in res.items():
        store.insert(table, rows)
    s = summary(res)
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    if not args.no_plot:
        plot(res, out / "dashboard.png")
    print(json.dumps(s, indent=2))
    print(f"results in {out.resolve()}")
    return s


if __name__ == "__main__":
    main()
