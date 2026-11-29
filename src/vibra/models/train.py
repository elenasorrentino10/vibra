"""Train the two models, export them to ONNX and log everything to MLflow.

Level 1, on the edge: an Isolation Forest trained on healthy data only. It answers
"is this machine still behaving as usual?" and needs no examples of faults.

Level 2, in the cloud: a Random Forest that names the most likely cause
(imbalance, misalignment, outer race, inner race) once level 1 raises a flag.

    python -m vibra.models.train --out models
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from vibra import __version__
from vibra.config import FAULTS
from vibra.edge.features import FEATURE_NAMES
from vibra.monitor import drift
from vibra.sim import dataset

SEED = 7
ANOMALY_QUANTILE = 0.01  # per load: 1 % of healthy calibration windows fall below the threshold


def calibrate(scores: np.ndarray, loads: np.ndarray) -> dict[str, dict[str, float]]:
    """Alarm threshold and typical healthy score for each training load.

    A machine at a higher load vibrates more even when healthy, so a single
    threshold would give more false alarms at the busiest operating point.
    """
    return {
        f"{load:.4f}": {
            "threshold": float(np.quantile(scores[np.isclose(loads, load)], ANOMALY_QUANTILE)),
            "healthy_median": float(np.median(scores[np.isclose(loads, load)])),
        }
        for load in np.unique(loads)
    }


def flag(scores: np.ndarray, loads: np.ndarray, cal: dict) -> np.ndarray:
    keys = np.array([float(k) for k in cal])
    th = np.array([cal[list(cal)[int(np.argmin(np.abs(keys - l)))]]["threshold"] for l in loads])
    return scores < th


def train(n_per_class: int = 300, seed: int = SEED, n_ref_per_load: int = 500) -> dict:
    X_tr, y_tr, _ = dataset.generate(n_per_class, dataset.TRAIN_LOADS, seed=seed)
    X_val, y_val, load_val = dataset.generate(n_per_class // 3, dataset.TRAIN_LOADS, seed=seed + 1)
    X_te, y_te, load_te = dataset.generate(n_per_class // 3, dataset.TEST_LOADS, seed=seed + 2)
    # held-out healthy windows to calibrate thresholds and the drift reference
    n_ref = n_ref_per_load * len(dataset.TRAIN_LOADS)
    X_ref, _, load_ref = dataset.generate(n_ref, dataset.TRAIN_LOADS, seed=seed + 3, faults=("normal",))

    normal = y_tr == "normal"
    anomaly = Pipeline(
        [("scale", StandardScaler()), ("iforest", IsolationForest(n_estimators=200, random_state=seed))]
    ).fit(X_tr[normal])
    cal = calibrate(anomaly.decision_function(X_ref), load_ref)

    classifier = Pipeline(
        [
            ("scale", StandardScaler()),
            ("rf", RandomForestClassifier(n_estimators=200, max_depth=12, random_state=seed)),
        ]
    ).fit(X_tr, y_tr)

    f_val = flag(anomaly.decision_function(X_val), load_val, cal)
    f_te = flag(anomaly.decision_function(X_te), load_te, cal)
    pred = classifier.predict(X_te)
    metrics = {
        "l1_detection_rate_seen_loads": float(f_val[y_val != "normal"].mean()),
        "l1_false_alarm_rate_seen_loads": float(f_val[y_val == "normal"].mean()),
        "l1_detection_rate_unseen_load": float(f_te[y_te != "normal"].mean()),
        "l1_false_alarm_rate_unseen_load": float(f_te[y_te == "normal"].mean()),
        "l2_macro_f1_seen_loads": float(f1_score(y_val, classifier.predict(X_val), average="macro")),
        "l2_macro_f1_unseen_load": float(f1_score(y_te, pred, average="macro")),
    }
    return {
        "anomaly": anomaly,
        "classifier": classifier,
        "calibration": cal,
        "metrics": metrics,
        "report": classification_report(y_te, pred, labels=list(FAULTS), output_dict=True, zero_division=0),
        "confusion": confusion_matrix(y_te, pred, labels=list(FAULTS)).tolist(),
        "reference": drift.reference(X_ref, load_ref),
        "n_per_class": n_per_class,
        "seed": seed,
    }


def export_onnx(result: dict, out: Path) -> None:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    inputs = [("features", FloatTensorType([None, len(FEATURE_NAMES)]))]
    opset = {"": 17, "ai.onnx.ml": 3}
    onx = convert_sklearn(result["anomaly"], initial_types=inputs, target_opset=opset)
    (out / "anomaly.onnx").write_bytes(onx.SerializeToString())
    rf = result["classifier"]
    onx = convert_sklearn(
        rf, initial_types=inputs, target_opset=opset, options={id(rf): {"zipmap": False}}
    )
    (out / "classifier.onnx").write_bytes(onx.SerializeToString())


def write_card(result: dict, out: Path) -> dict:
    card = {
        "vibra_version": __version__,
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "features": list(FEATURE_NAMES),
        "classes": [str(c) for c in result["classifier"].classes_],
        "anomaly_calibration": result["calibration"],
        "metrics": result["metrics"],
        "confusion_unseen_load": {"labels": list(FAULTS), "matrix": result["confusion"]},
        "drift_reference": result["reference"],
        "data": {
            "source": "synthetic (vibra.sim.motor)",
            "train_loads": list(dataset.TRAIN_LOADS),
            "test_loads": list(dataset.TEST_LOADS),
            "severity_range": list(dataset.SEVERITY_RANGE),
            "n_per_class": result["n_per_class"],
            "seed": result["seed"],
        },
    }
    (out / "model_card.json").write_text(json.dumps(card, indent=2))
    return card


def log_mlflow(result: dict, out: Path) -> None:
    import mlflow
    import mlflow.sklearn

    mlflow.set_experiment("vibra")
    with mlflow.start_run(run_name=f"train-{time.strftime('%Y%m%d-%H%M%S')}"):
        mlflow.log_params(
            {
                "n_per_class": result["n_per_class"],
                "seed": result["seed"],
                "anomaly_quantile": ANOMALY_QUANTILE,
                "train_loads": ",".join(f"{x:.2f}" for x in dataset.TRAIN_LOADS),
                "test_loads": ",".join(f"{x:.2f}" for x in dataset.TEST_LOADS),
            }
        )
        mlflow.log_metrics(result["metrics"])
        for load, c in result["calibration"].items():
            mlflow.log_metric(f"threshold_load_{float(load):.2f}", c["threshold"])
        mlflow.log_artifacts(str(out), artifact_path="export")
        example = np.zeros((1, len(FEATURE_NAMES)), dtype=np.float32)
        # we trained these trees ourselves, so their node storage can be trusted when loading
        trusted = ["sklearn.tree._tree.Tree"]
        register = os.environ.get("VIBRA_REGISTER_MODELS", "1") == "1"
        mlflow.sklearn.log_model(
            result["anomaly"],
            name="anomaly",
            input_example=example,
            skops_trusted_types=trusted,
            registered_model_name="vibra-anomaly" if register else None,
        )
        mlflow.sklearn.log_model(
            result["classifier"],
            name="classifier",
            input_example=example,
            skops_trusted_types=trusted,
            registered_model_name="vibra-classifier" if register else None,
        )


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.environ.get("VIBRA_MODELS_DIR", "models"))
    ap.add_argument("--n-per-class", type=int, default=300)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-ref-per-load", type=int, default=500)
    ap.add_argument("--mlflow", action="store_true", default=bool(os.environ.get("MLFLOW_TRACKING_URI")),
                    help="log to MLflow (on by default when MLFLOW_TRACKING_URI is set)")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    result = train(args.n_per_class, args.seed, args.n_ref_per_load)
    export_onnx(result, out)
    card = write_card(result, out)
    if args.mlflow:
        log_mlflow(result, out)
    print(json.dumps(card["metrics"], indent=2))
    print(f"models written to {out.resolve()}")
    return card


if __name__ == "__main__":
    main()
