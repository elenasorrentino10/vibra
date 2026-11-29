"""Data drift with the Population Stability Index (PSI).

The reference is the distribution of each feature on healthy training data, kept
separately for each training load: a machine running steadily at one load must be
compared with that load, not with the mix of all of them. Bins are quantiles of
the reference. Common reading of PSI: below 0.1 stable, 0.1 to 0.2 moderate
shift, above 0.2 significant shift.

PSI needs enough samples on both sides: even without drift it is about
(b - 1) * (1/n_ref + 1/n_cur) for b bins. With 5 bins, 500 reference windows per
load and 96 recent windows the floor is about 0.05. Since the largest of eleven
features is taken, the alert line is set a little higher than usual, at 0.25.
"""

from __future__ import annotations

import numpy as np

from vibra.edge.features import FEATURE_NAMES

PSI_ALERT = 0.25
LOAD_TOLERANCE = 0.1  # farther than this from every training load = unseen condition
N_BINS = 5
_EPS = 1e-4


def _edges(X: np.ndarray) -> dict[str, list[float]]:
    qs = np.linspace(0, 1, N_BINS + 1)[1:-1]
    return {name: np.quantile(X[:, i], qs).tolist() for i, name in enumerate(FEATURE_NAMES)}


def reference(X: np.ndarray, loads: np.ndarray) -> dict[str, dict[str, list[float]]]:
    """Inner bin edges per training load and per feature, saved with the model."""
    return {f"{load:.4f}": _edges(X[np.isclose(loads, load)]) for load in np.unique(loads)}


def psi(edges: list[float], current: np.ndarray) -> float:
    counts = np.bincount(np.searchsorted(edges, current, side="right"), minlength=len(edges) + 1)
    cur = np.clip(counts / max(len(current), 1), _EPS, None)
    ref = np.full(len(edges) + 1, 1 / (len(edges) + 1))
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def report(ref: dict[str, dict[str, list[float]]], X: np.ndarray, load: float) -> dict:
    """Compare recent windows X, taken at `load`, with the nearest training load."""
    nearest = min(ref, key=lambda k: abs(float(k) - load))
    unseen_load = abs(float(nearest) - load) > LOAD_TOLERANCE
    scores = {name: psi(ref[nearest][name], X[:, i]) for i, name in enumerate(FEATURE_NAMES)}
    top = max(scores, key=scores.get)
    return {
        "psi": scores,
        "max_psi": scores[top],
        "top_feature": "load" if unseen_load else top,
        "reference_load": float(nearest),
        "unseen_load": unseen_load,
        "drifted": unseen_load or scores[top] > PSI_ALERT,
    }
