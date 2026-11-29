import numpy as np
import pytest

from vibra.monitor import drift
from vibra.wellbeing import rules


def _ref(rng, n=600):
    X = rng.normal(size=(n, 11))
    return drift.reference(X, np.zeros(n)), X


def test_psi_is_small_without_drift():
    rng = np.random.default_rng(0)
    ref, _ = _ref(rng)
    rep = drift.report(ref, rng.normal(size=(96, 11)), load=0.0)
    assert not rep["drifted"]
    assert rep["max_psi"] < drift.PSI_ALERT


def test_psi_flags_a_shift():
    rng = np.random.default_rng(1)
    ref, _ = _ref(rng)
    cur = rng.normal(size=(96, 11))
    cur[:, 3] += 1.5
    rep = drift.report(ref, cur, load=0.0)
    assert rep["drifted"] and rep["top_feature"] == "kurtosis"


def test_unseen_load_is_drift_even_if_features_look_fine():
    rng = np.random.default_rng(2)
    ref, _ = _ref(rng)
    rep = drift.report(ref, rng.normal(size=(96, 11)), load=1.0)
    assert rep["unseen_load"] and rep["drifted"] and rep["top_feature"] == "load"


def test_lex_8h():
    assert rules.lex_8h(np.array([85.0]), 8.0) == pytest.approx(85.0)
    # 4 hours at 88 dB(A) and 4 hours of silence: half the energy, about 3 dB less
    assert rules.lex_8h(np.array([88.0]), 4.0) == pytest.approx(85.0, abs=0.02)


def test_noise_action_values():
    assert rules.noise_status(79.9) == rules.OK
    assert rules.noise_status(80.0) == rules.WARN
    assert rules.noise_status(85.0) == rules.ALERT


def test_light_and_climate_only_matter_on_shift():
    on = rules.evaluate(70, lux=150, temp_c=29, humidity=50, occupied=True)
    off = rules.evaluate(70, lux=0, temp_c=29, humidity=50, occupied=False)
    assert on["light"] == rules.WARN and on["temperature"] == rules.WARN
    assert off["overall"] == rules.OK
