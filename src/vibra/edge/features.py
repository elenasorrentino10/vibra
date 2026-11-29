"""Features computed on the edge, from one window of vibration.

On the planned ESP32 these run in fixed point. Here they run in NumPy, with the
same math, so the cloud side receives eleven numbers per second instead of 3200
raw samples. The shaft speed is assumed known (from the drive or a tachometer).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt
from scipy.stats import kurtosis, skew

from vibra.config import BEARING, FS

FEATURE_NAMES = (
    "rms",
    "peak",
    "crest",
    "kurtosis",
    "skewness",
    "amp_1x",
    "amp_2x",
    "amp_3x",
    "env_bpfo",
    "env_bpfi",
    "hf_rms",
)

BAND_HZ = (800.0, 1500.0)  # band around the structural resonance, for the envelope
_SOS = {}


def _sos(fs: int):
    if fs not in _SOS:
        _SOS[fs] = butter(4, BAND_HZ, btype="bandpass", fs=fs, output="sos")
    return _SOS[fs]


def _amplitude_spectrum(x: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray]:
    w = np.hanning(len(x))
    spec = np.abs(np.fft.rfft((x - x.mean()) * w)) * 2 / w.sum()
    return np.fft.rfftfreq(len(x), 1 / fs), spec


def _peak_near(freqs: np.ndarray, spec: np.ndarray, f0: float, tol: float = 0.03) -> float:
    band = (freqs >= f0 * (1 - tol)) & (freqs <= f0 * (1 + tol))
    return float(spec[band].max()) if band.any() else 0.0


def extract(x: np.ndarray, rpm: float, fs: int = FS) -> np.ndarray:
    """Return the feature vector (order of FEATURE_NAMES) for one window."""
    x = np.asarray(x, dtype=np.float64)
    fr = rpm / 60
    rms = float(np.sqrt(np.mean(x**2)))
    peak = float(np.max(np.abs(x)))

    freqs, spec = _amplitude_spectrum(x, fs)
    hf = sosfiltfilt(_sos(fs), x)
    env = np.abs(hilbert(hf))
    efreqs, espec = _amplitude_spectrum(env, fs)

    return np.array(
        [
            rms,
            peak,
            peak / rms if rms > 0 else 0.0,
            float(kurtosis(x, fisher=False)),
            float(skew(x)),
            _peak_near(freqs, spec, fr),
            _peak_near(freqs, spec, 2 * fr),
            _peak_near(freqs, spec, 3 * fr),
            _peak_near(efreqs, espec, BEARING.bpfo(fr)),
            _peak_near(efreqs, espec, BEARING.bpfi(fr)),
            float(np.sqrt(np.mean(hf**2))),
        ],
        dtype=np.float32,
    )


def extract_dict(x: np.ndarray, rpm: float, fs: int = FS) -> dict[str, float]:
    return {k: float(v) for k, v in zip(FEATURE_NAMES, extract(x, rpm, fs))}
