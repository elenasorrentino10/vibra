"""Synthetic vibration of a motor and its rolling bearing.

Every fault is built from the physics it comes from, so the model has to learn the
same signatures a maintenance engineer looks for:

* imbalance: a stronger component at the shaft speed (1x)
* misalignment: a stronger 2x component, plus some 1x and 3x
* outer race defect: a short impact every time a ball passes the defect, at BPFO.
  Each impact rings the structure at its resonance, so the defect shows up in the
  envelope of the high-frequency band, not in the raw spectrum
* inner race defect: impacts at BPFI, modulated by the shaft rotation because the
  defect turns in and out of the load zone

Amplitudes are in g. They are plausible for a small motor on a bench, not
calibrated on a specific machine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vibra.config import BEARING, FAULTS, FS, WINDOW_S, rpm_at_load

RESONANCE_HZ = 1150.0  # structural resonance excited by bearing impacts
DAMPING = 0.05


@dataclass(frozen=True)
class OperatingPoint:
    load: float = 0.5  # 0 = idle, 1 = rated load

    @property
    def rpm(self) -> float:
        return rpm_at_load(self.load)


def _impulse_response(fs: int) -> np.ndarray:
    t = np.arange(int(0.02 * fs)) / fs
    wn = 2 * np.pi * RESONANCE_HZ
    wd = wn * np.sqrt(1 - DAMPING**2)
    return np.exp(-DAMPING * wn * t) * np.sin(wd * t)


def _impacts(rate_hz: float, n: int, fs: int, rng: np.random.Generator) -> np.ndarray:
    """Impulse train at rate_hz with 1-2 % random slip, as in real bearings."""
    train = np.zeros(n)
    period = fs / rate_hz
    pos = rng.uniform(0, period)
    while pos < n:
        train[int(pos)] = rng.uniform(0.8, 1.2)
        pos += period * (1 + rng.normal(0, 0.01))
    return train


def simulate_window(
    fault: str = "normal",
    severity: float = 0.0,
    op: OperatingPoint = OperatingPoint(),
    rng: np.random.Generator | None = None,
    fs: int = FS,
    duration_s: float = WINDOW_S,
) -> np.ndarray:
    """Return one window of acceleration (g) for the given fault and severity (0..1)."""
    if fault not in FAULTS:
        raise ValueError(f"unknown fault {fault!r}, expected one of {FAULTS}")
    rng = rng or np.random.default_rng()
    severity = float(np.clip(severity, 0.0, 1.0)) if fault != "normal" else 0.0
    n = int(fs * duration_s)
    t = np.arange(n) / fs
    fr = op.rpm / 60 * (1 + rng.normal(0, 0.002))

    # healthy machine: running harmonics, broadband noise, slow baseline wander
    a1 = 0.05 * (0.8 + 0.4 * op.load) * rng.uniform(0.9, 1.1)
    a2, a3 = 0.015 * rng.uniform(0.8, 1.2), 0.005 * rng.uniform(0.8, 1.2)
    if fault == "imbalance":
        a1 += 0.25 * severity
    elif fault == "misalignment":
        a1 += 0.05 * severity
        a2 += 0.15 * severity
        a3 += 0.05 * severity

    p = rng.uniform(0, 2 * np.pi, 3)
    x = (
        a1 * np.sin(2 * np.pi * fr * t + p[0])
        + a2 * np.sin(2 * np.pi * 2 * fr * t + p[1])
        + a3 * np.sin(2 * np.pi * 3 * fr * t + p[2])
    )
    x += rng.normal(0, 0.02 * (1 + 0.3 * op.load), n)
    x += 0.01 * np.sin(2 * np.pi * rng.uniform(0.2, 1.0) * t + rng.uniform(0, 2 * np.pi))

    if fault in ("outer_race", "inner_race"):
        rate = BEARING.bpfo(fr) if fault == "outer_race" else BEARING.bpfi(fr)
        train = _impacts(rate, n, fs, rng)
        if fault == "inner_race":
            train *= 1 + 0.8 * np.cos(2 * np.pi * fr * t + rng.uniform(0, 2 * np.pi))
        gain = 0.6 if fault == "outer_race" else 0.5
        x += gain * severity * np.convolve(train, _impulse_response(fs))[:n]

    return x.astype(np.float32)
