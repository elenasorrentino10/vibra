import numpy as np
import pytest

from vibra.config import BEARING, FS, rpm_at_load
from vibra.edge.features import FEATURE_NAMES, extract_dict
from vibra.sim.motor import OperatingPoint, simulate_window


def feats(fault, severity, load=0.5, seed=0):
    op = OperatingPoint(load)
    return extract_dict(simulate_window(fault, severity, op, np.random.default_rng(seed)), op.rpm)


def test_bearing_frequencies_match_the_formula():
    fr = 1797 / 60
    assert BEARING.bpfo(fr) == pytest.approx(3.585 * fr, rel=1e-3)
    assert BEARING.bpfi(fr) == pytest.approx(5.415 * fr, rel=1e-3)


def test_shaft_slows_down_with_load():
    assert rpm_at_load(1.0) < rpm_at_load(0.0)


def test_window_shape_and_reproducibility():
    a = simulate_window("normal", 0, OperatingPoint(), np.random.default_rng(1))
    b = simulate_window("normal", 0, OperatingPoint(), np.random.default_rng(1))
    assert a.shape == (FS,) and np.array_equal(a, b)


def test_unknown_fault_is_rejected():
    with pytest.raises(ValueError):
        simulate_window("broken")


def test_features_recover_a_pure_sine():
    t = np.arange(FS) / FS
    rpm = 1800.0
    x = 0.3 * np.sin(2 * np.pi * rpm / 60 * t)
    f = extract_dict(x, rpm)
    assert list(f) == list(FEATURE_NAMES)
    assert f["amp_1x"] == pytest.approx(0.3, rel=0.05)
    assert f["rms"] == pytest.approx(0.3 / np.sqrt(2), rel=0.01)
    assert f["crest"] == pytest.approx(np.sqrt(2), rel=0.02)


@pytest.mark.parametrize(
    "fault, feature",
    [
        ("imbalance", "amp_1x"),
        ("misalignment", "amp_2x"),
        ("outer_race", "env_bpfo"),
        ("inner_race", "env_bpfi"),
    ],
)
def test_each_fault_shows_its_physical_signature(fault, feature):
    healthy = np.mean([feats("normal", 0, seed=s)[feature] for s in range(5)])
    faulty = np.mean([feats(fault, 0.5, seed=s)[feature] for s in range(5)])
    assert faulty > 3 * healthy


def test_bearing_defects_raise_kurtosis():
    assert feats("outer_race", 0.8)["kurtosis"] > feats("normal", 0)["kurtosis"] + 1
