"""The demo plant: one line, three machines, 24 simulated hours.

* press-01 stays healthy, with its load following the shifts
* pump-02 develops an outer race bearing defect from hour 6, which grows
  exponentially, as wear usually does
* fan-03 is healthy, but from hour 14 it runs at full load, a condition missing
  from the training data. Nothing is broken: this is data drift
* the lamps of line A lose half their output from hour 18 (well-being alert)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from vibra.sim.environment import on_shift

SITE = "plant-1"
ZONE = "line-a"
DURATION_H = 24.0
STEP_MIN = 5.0


@dataclass(frozen=True)
class MachineState:
    load: float
    fault: str
    severity: float
    running: bool


def _shift_load(hour: float, busy: float, quiet: float) -> float:
    return busy if 8 <= hour % 24 < 18 else quiet


def machine_state(machine: str, hour: float) -> MachineState:
    running = on_shift(hour)
    if machine == "press-01":
        return MachineState(_shift_load(hour, 2 / 3, 1 / 3), "normal", 0.0, running)
    if machine == "pump-02":
        onset = 6.0
        sev = 0.0 if hour < onset else min(1.0, 0.02 * math.exp(0.15 * (hour - onset)))
        return MachineState(1 / 3, "outer_race" if sev > 0 else "normal", sev, True)
    if machine == "fan-03":
        return MachineState(1.0 if hour >= 14 else 1 / 3, "normal", 0.0, True)
    raise KeyError(machine)


MACHINES = ("press-01", "pump-02", "fan-03")


def line_activity(hour: float) -> float:
    states = [machine_state(m, hour) for m in MACHINES]
    return sum(s.load for s in states if s.running) / len(states)


def lamp_fault(hour: float) -> bool:
    return hour >= 18
