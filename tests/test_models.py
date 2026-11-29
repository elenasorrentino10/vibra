import json

import numpy as np
import onnxruntime as ort
import pytest

from vibra.models import train
from vibra.models.runtime import AnomalyModel, CauseModel, health_index
from vibra.models.trend import hours_to_alarm
from vibra.sim import dataset


def test_export_writes_models_and_card(models_dir):
    card = json.loads((models_dir / "model_card.json").read_text())
    assert (models_dir / "anomaly.onnx").exists() and (models_dir / "classifier.onnx").exists()
    assert set(card["metrics"]) >= {"l1_false_alarm_rate_seen_loads", "l2_macro_f1_unseen_load"}
    assert len(card["anomaly_calibration"]) == len(dataset.TRAIN_LOADS)
    assert card["data"]["source"].startswith("synthetic")


def test_onnx_matches_scikit_learn():
    res = train.train(n_per_class=60, n_ref_per_load=60)
    X, _, _ = dataset.generate(10, dataset.LOADS, seed=99)
    from tempfile import TemporaryDirectory
    from pathlib import Path

    with TemporaryDirectory() as d:
        train.export_onnx(res, Path(d))
        a = ort.InferenceSession(str(Path(d) / "anomaly.onnx"))
        scores = a.run(None, {"features": X})[1].ravel()
        np.testing.assert_allclose(scores, res["anomaly"].decision_function(X), atol=1e-4)
        c = ort.InferenceSession(str(Path(d) / "classifier.onnx"))
        proba = c.run(None, {"features": X})[1]
        np.testing.assert_allclose(proba, res["classifier"].predict_proba(X), atol=1e-4)


def test_level1_separates_healthy_from_clear_faults(models_dir):
    m = AnomalyModel(models_dir)
    X, y, load = dataset.generate(20, dataset.TRAIN_LOADS, seed=123, severity_range=(0.5, 1.0))
    health = np.array([m.health(m.score(x), l)[0] for x, l in zip(X, load)])
    assert np.mean(health[y == "normal"] >= 50) > 0.9
    assert np.mean(health[y != "normal"] < 50) > 0.9


def test_level2_names_clear_faults(models_dir):
    m = CauseModel(models_dir)
    X, y, _ = dataset.generate(20, dataset.TRAIN_LOADS, seed=321, severity_range=(0.5, 1.0))
    pred = np.array(m.classes)[m.predict_proba(X).argmax(axis=1)]
    assert np.mean(pred == y) > 0.9


def test_health_index_scale():
    assert health_index(1.0, threshold=0.0, healthy_median=1.0) == 100
    assert health_index(0.0, threshold=0.0, healthy_median=1.0) == 50
    assert health_index(-5.0, threshold=0.0, healthy_median=1.0) == 0


def test_hours_to_alarm_on_a_clean_decline():
    hours = np.arange(0, 3, 0.1)
    health = 90 - 10 * hours  # 10 points per hour; median of the last 5 points is 63
    assert hours_to_alarm(hours, health) == pytest.approx(1.3, abs=0.05)


def test_no_countdown_for_a_flat_noisy_machine():
    rng = np.random.default_rng(0)
    hours = np.arange(0, 3, 1 / 12)
    assert hours_to_alarm(hours, 95 + rng.normal(0, 5, len(hours))) is None
