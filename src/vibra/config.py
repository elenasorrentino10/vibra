"""Shared constants.

The sampling rate matches the ADXL345 accelerometer planned for the physical bench
(maximum output data rate 3200 Hz), so the simulated signal already looks like what
the cheap sensor will deliver, not like a lab dataset sampled at 12 kHz or more.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

FS = 3200  # Hz, sampling rate
WINDOW_S = 1.0  # seconds of signal per measurement window
NOMINAL_RPM = 1797.0  # 2-pole induction motor at no load (about 30 Hz shaft speed)
RPM_DROP_AT_FULL_LOAD = 67.0  # slip: the shaft slows down a little as load grows

FAULTS = ("normal", "imbalance", "misalignment", "outer_race", "inner_race")


@dataclass(frozen=True)
class Bearing:
    """Deep-groove ball bearing geometry (values of a common 6205 bearing)."""

    n_balls: int = 9
    ball_d_mm: float = 7.94
    pitch_d_mm: float = 39.04
    contact_deg: float = 0.0

    def _ratio(self) -> float:
        return self.ball_d_mm / self.pitch_d_mm * math.cos(math.radians(self.contact_deg))

    def bpfo(self, shaft_hz: float) -> float:
        """Ball pass frequency, outer race: BPFO = N/2 * fr * (1 - d/D cos phi)."""
        return self.n_balls / 2 * shaft_hz * (1 - self._ratio())

    def bpfi(self, shaft_hz: float) -> float:
        """Ball pass frequency, inner race: BPFI = N/2 * fr * (1 + d/D cos phi)."""
        return self.n_balls / 2 * shaft_hz * (1 + self._ratio())


BEARING = Bearing()


def rpm_at_load(load: float) -> float:
    """Shaft speed for a load between 0 (idle) and 1 (rated load)."""
    return NOMINAL_RPM - RPM_DROP_AT_FULL_LOAD * load
