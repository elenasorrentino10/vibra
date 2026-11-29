# vibra

**A motor changes its vibration before it fails. vibra listens to it, says when something is off and what the fault probably is, and also checks that the people working next to the machine have decent noise, light and climate.**

![ci](https://github.com/elenasorrentino10/vibra/actions/workflows/ci.yml/badge.svg) ![status](https://img.shields.io/badge/status-work%20in%20progress-orange)

> 🚧 **Work in progress.** This repository is public while it is being built. Expect changes; see the roadmap below for what is done and what is next.

> **v0.1 is fully simulated.** No sensor yet: a physics-based simulator produces the vibration and the environment of a small production line. Every number below comes from that synthetic data. The physical bench comes in v0.3.

![One simulated day on line A](docs/img/demo-dashboard.png)

*One simulated day, produced by `python -m vibra.demo` (no Docker needed). pump-02 develops an outer race bearing defect from 06:00. fan-03 is healthy but switches at 14:00 to a load the models have never seen. The line's lamps lose half their output at 18:00.*

## How it works

```mermaid
flowchart LR
  subgraph Edge["Edge (simulated sensor node)"]
    S[Vibration simulator<br/>3.2 kHz, physics of faults] --> F[11 features<br/>RMS, kurtosis, 1x 2x 3x,<br/>envelope at BPFO / BPFI]
    F --> L1[Level 1: anomaly model<br/>ONNX, health 0-100]
    E[Environment simulator<br/>noise, light, climate]
  end
  L1 -->|MQTT| B[Mosquitto]
  E -->|MQTT| B
  B --> I[Ingest service]
  subgraph Cloud
    I --> L2[Level 2: cause of the fault<br/>ONNX]
    I --> T[Trend: hours to alarm]
    I --> D[Drift monitor: PSI]
    I --> W[Well-being rules]
    L2 & T & D & W --> DB[(TimescaleDB)]
    DB --> G[Grafana]
    TR[Trainer] --> R[MLflow<br/>runs + model registry]
    TR -->|ONNX + model card| L1 & L2
  end
```

1. **Signal.** The simulator builds each fault from its physics. Imbalance raises the 1x component, misalignment the 2x. A bearing defect sends a short impact every time a ball passes it. That happens at the ball pass frequency, for the outer race `BPFO = N/2 · fr · (1 − d/D · cos φ)`. Each impact rings the structure at its resonance. The sampling rate is 3.2 kHz, the maximum of the ADXL345 accelerometer planned for the bench.
2. **Edge features.** Each 1-second window becomes 11 numbers. The bearing frequencies are found in the envelope spectrum of the 800–1500 Hz band, the classic method for rolling bearings.
3. **Level 1, on the edge.** An Isolation Forest trained only on healthy data. It needs no examples of faults. Its score becomes a health index: 100 means typical healthy behaviour, 50 is the alarm line. The threshold is calibrated separately for each load, because a healthy machine vibrates more at higher load. An alarm needs 3 consecutive windows to be confirmed.
4. **Level 2, in the cloud.** A Random Forest names the most likely cause: imbalance, misalignment, outer race or inner race. It runs only after level 1 confirms an alarm. When it is not confident, it says `unknown`.
5. **Trend.** A straight line through the last 3 hours of health gives the hours left before the alarm line. It is shown only when the decline is statistically clear.
6. **Drift.** For each feature, the Population Stability Index (PSI) compares the last 8 hours with healthy training data at the same load. A load the models have never seen is reported at once.
7. **Operator well-being (Industry 5.0).** Daily noise exposure LEX,8h is checked against the EU action values of 80 and 85 dB(A) (Directive 2003/10/EC, in Italy D.Lgs. 81/2008). Light and climate are checked against configurable comfort values, only while the line is staffed.
8. **MLOps.** The trainer logs parameters, metrics and both models to MLflow, and registers them as `vibra-anomaly` and `vibra-classifier`. It exports them to ONNX together with a `model_card.json` (thresholds, metrics, drift reference, data description). Edge and cloud run the ONNX files with onnxruntime, without scikit-learn.

## Results on synthetic data

Trained on three load conditions (0, 1/3, 2/3 of rated load). Tested on those three loads with new random draws, and on a fourth load (full load) never seen in training. Fault severity is drawn between 0.05 and 1, so the set includes faults barely above the noise. Values from `models/model_card.json`, seed 7.

| Measure | Seen loads | Unseen load (full) |
|---|---:|---:|
| Level 1: faults detected | 97.5 % | 99.8 % |
| Level 1: false alarms on healthy windows | 1.0 % | **35 %** |
| Level 2: macro F1 over 5 classes | 0.99 | 0.86 |
| ONNX size, level 1 / level 2 | 1.8 MB / 0.43 MB | |

**Main finding.** At an unseen load the models are no longer reliable. A healthy machine at full load vibrates more. Level 1 reads this as a fault in 35 % of the windows, and level 2 often calls it "imbalance" (56 of 100 healthy test windows). The high detection rate at full load is inflated for the same reason. This is why vibra watches drift. In the demo, fan-03 runs at full load from 14:00. The drift monitor reports "load never seen in training" at 14:55, and most of fan-03's alarms are labelled `unknown`. The right response is to collect data at that load and retrain, not to replace the fan.

**In the demo day:**

- the bearing defect on pump-02 starts at 06:00. Drift on its features appears at 07:55, and the first confirmed alarm comes at 08:55. Until about 12:30 the fault is too faint for level 2, which says `unknown`. After that it names `outer_race`
- press-01, healthy, raises no alarm all day, even though its load changes at 08:00 and 18:00
- noise exposure LEX,8h passes 80 dB(A) at 17:35, and light falls below 300 lux at 18:00

These numbers describe a simulator I wrote. They show that the system works end to end, not how it would perform on a real machine. Synthetic faults are cleaner than real ones.

## Limits

- **Everything is simulated.** Real sensors add mounting resonances, temperature drift, saturation, missing samples and faults that mix with each other. Real data comes in v0.2 (public CWRU bearing dataset) and v0.3 (own bench).
- **Shaft speed is assumed known**, as if it came from the drive. Without a tachometer it would have to be estimated from the spectrum.
- **The "hours to alarm" is a linear extrapolation**, not a remaining-useful-life model. In the demo it appears only shortly before the alarm, because the simulated wear grows exponentially.
- **The models are not edge-sized yet.** 1.8 MB of trees do not fit an ESP32. The int8 neural network is planned for v0.3.
- **No security on the wire.** MQTT runs without TLS or authentication, and the passwords in `docker-compose.yml` are demo values. The stack is meant for a local machine only.
- **Well-being thresholds are a screening aid.** They are not a noise or lighting assessment under the law, which requires measurements to standard methods.
- **vibra is a monitoring aid.** It is not a safety function and does not replace lockout procedures or machine safety systems.

## Run it

**Without Docker** (Python 3.11+): trains the models if missing, simulates the day and writes `demo_out/dashboard.png`, `demo_out/summary.json` and a SQLite database.

```bash
git clone https://github.com/elenasorrentino10/vibra && cd vibra
pip install -e ".[dev]"
python -m vibra.demo
pytest
```

**Full stack with Docker**: Mosquitto, TimescaleDB, MLflow, Grafana, plus the trainer, edge and ingest services. Simulated time runs 300 times faster, so one day takes about 5 minutes.

```bash
docker compose up -d --build     # or: make simulate
```

![Grafana dashboard of the running stack](docs/img/grafana.png)

*The Grafana dashboard, captured automatically by CI from the running stack. About five minutes of real time cover one simulated day. At the right edge the scenario starts again from midnight, so pump-02's health goes back up and its drift begins to fall.*

- Grafana: http://localhost:3000 (dashboard "vibra · line A", read-only access without login)
- MLflow: http://localhost:5000 (experiment `vibra`, models `vibra-anomaly` and `vibra-classifier`)
- `python scripts/check_stack.py` checks that data flows from MQTT to the database, that every Grafana panel returns rows and that both models are registered. CI runs the same checks on every push.

## Repository

```
src/vibra/
  sim/        motor.py (vibration physics), environment.py, scenario.py (the demo day), dataset.py
  edge/       features.py, publisher.py (MQTT)
  models/     train.py (MLflow, ONNX export), runtime.py (onnxruntime), trend.py
  monitor/    drift.py (PSI)
  wellbeing/  rules.py (noise, light, climate)
  ingest/     subscriber.py (MQTT -> TimescaleDB)
  pipeline.py EdgeNode and CloudProcessor, shared by the demo and the stack
  demo.py     everything in one process
docker/       Mosquitto config, Grafana datasource and dashboard
scripts/      dashboard generator, stack smoke test, Grafana screenshot
tests/        26 tests: signal physics, features, ONNX vs scikit-learn, drift, well-being, pipeline
```

## Roadmap

- [x] **v0.1** Simulator, edge features, two-level models, MQTT, TimescaleDB, Grafana, MLflow registry, ONNX, drift, well-being, CI
- [ ] **v0.2** OPC UA bridge to a simulated PLC, a simple digital-twin view, public CWRU dataset with DVC, TLS and per-device credentials on MQTT
- [ ] **v0.3** Physical bench (ESP32 + ADXL345, low-voltage DC motor) and an int8 neural network on the device
- [ ] **v1.0** Over-the-air model updates, energy module, field test report

## Background

vibra is a public, rebuilt version of themes from my work at the MADE Competence Center (Politecnico di Milano), described in my ITS thesis "AIoT & Industria 5.0": an edge-cloud architecture, MQTT towards the cloud and OPC UA towards machines, two levels of models (first detect, then explain), and environmental sensors used for the people as well as the machines. No data, code or material from that work is used here: everything is written from scratch on synthetic data.

The stack (MQTT, a time-series database, Grafana, ONNX models, a digital twin) is inspired by the open-source platform [OSI4IoT](https://github.com/osi4iot/osi4iot) (Apache-2.0). No code is taken from it. vibra adds the MLOps loop: model registry, model card and drift monitoring.

## License

Code under MIT. The data is synthetic and produced by the code in this repository.
