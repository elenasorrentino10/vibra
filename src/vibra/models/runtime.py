"""Run the exported ONNX models with onnxruntime (no scikit-learn needed)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


def health_index(score: float | np.ndarray, threshold: float, healthy_median: float):
    """Map the anomaly score to 0..100: 100 = typical healthy, 50 = alarm threshold."""
    span = max(healthy_median - threshold, 1e-9)
    return np.clip(50 + 50 * (np.asarray(score) - threshold) / span, 0, 100)


class _Session:
    def __init__(self, path: Path):
        self.sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input = self.sess.get_inputs()[0].name
        self.outputs = [o.name for o in self.sess.get_outputs()]

    def run(self, X: np.ndarray) -> dict[str, np.ndarray]:
        res = self.sess.run(None, {self.input: np.asarray(X, dtype=np.float32).reshape(-1, X.shape[-1])})
        return dict(zip(self.outputs, res))


class AnomalyModel:
    """Level 1, meant for the edge. Thresholds depend on the current load."""

    def __init__(self, models_dir: str | Path):
        d = Path(models_dir)
        self.card = json.loads((d / "model_card.json").read_text())
        self.session = _Session(d / "anomaly.onnx")
        self.calibration = {float(k): v for k, v in self.card["anomaly_calibration"].items()}

    def score(self, X: np.ndarray) -> np.ndarray:
        out = self.session.run(np.atleast_2d(X))
        return out["scores"].ravel()

    def calibration_for(self, load: float) -> dict[str, float]:
        """Calibration of the nearest training load."""
        return self.calibration[min(self.calibration, key=lambda k: abs(k - load))]

    def health(self, scores: np.ndarray, load: float) -> np.ndarray:
        c = self.calibration_for(load)
        return health_index(scores, c["threshold"], c["healthy_median"])


class CauseModel:
    """Level 2, meant for the cloud."""

    def __init__(self, models_dir: str | Path):
        d = Path(models_dir)
        self.card = json.loads((d / "model_card.json").read_text())
        self.session = _Session(d / "classifier.onnx")
        self.classes = self.card["classes"]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        out = self.session.run(np.atleast_2d(X))
        return out["probabilities"]
