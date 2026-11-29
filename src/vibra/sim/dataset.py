"""Labelled training data from the simulator.

Load conditions mimic a test rig run at four loads. Training uses the first three,
the test uses the fourth, so the reported numbers measure generalisation to an
operating condition the model has never seen.
"""

from __future__ import annotations

import numpy as np

from vibra.config import FAULTS
from vibra.edge.features import extract
from vibra.sim.motor import OperatingPoint, simulate_window

LOADS = (0.0, 1 / 3, 2 / 3, 1.0)
TRAIN_LOADS = LOADS[:3]
TEST_LOADS = LOADS[3:]
SEVERITY_RANGE = (0.05, 1.0)


def generate(
    n_per_class: int,
    loads: tuple[float, ...],
    seed: int = 0,
    severity_range: tuple[float, float] = SEVERITY_RANGE,
    faults: tuple[str, ...] = FAULTS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return features X, labels y (fault names) and the load of each row."""
    rng = np.random.default_rng(seed)
    X, y, load = [], [], []
    for fault in faults:
        for i in range(n_per_class):
            op = OperatingPoint(loads[i % len(loads)])
            sev = 0.0 if fault == "normal" else rng.uniform(*severity_range)
            X.append(extract(simulate_window(fault, sev, op, rng), op.rpm))
            y.append(fault)
            load.append(op.load)
    return np.vstack(X), np.array(y), np.array(load)
