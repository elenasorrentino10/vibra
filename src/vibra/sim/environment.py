"""Synthetic environment of a production line: noise, light, temperature, humidity.

A two-shift day (06:00 to 22:00). Noise follows machine activity, light mixes
daylight from the windows with the lamps, temperature rises during the day and
with the machines running.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SHIFT_START_H, SHIFT_END_H = 6.0, 22.0


@dataclass(frozen=True)
class EnvReading:
    noise_dba: float
    lux: float
    temp_c: float
    humidity_pct: float


def on_shift(hour_of_day: float) -> bool:
    return SHIFT_START_H <= hour_of_day % 24 < SHIFT_END_H


def sample(hour: float, activity: float, rng: np.random.Generator, lamp_fault: bool = False) -> EnvReading:
    """One reading. hour counts from midnight of day 0; activity is 0..1."""
    h = hour % 24
    daylight = max(0.0, np.sin(np.pi * (h - 7) / 12)) * 250 if 7 <= h <= 19 else 0.0
    lamps = (180 if lamp_fault else 380) if on_shift(h) else 20
    noise = 62 + 30 * activity + rng.normal(0, 1.5)
    if activity > 0 and rng.random() < 0.05:  # occasional impacts, e.g. a dropped part
        noise += rng.uniform(4, 8)
    temp = 19 + 3 * np.sin(np.pi * (h - 9) / 12) + 3 * activity + rng.normal(0, 0.2)
    hum = 52 - 6 * np.sin(np.pi * (h - 9) / 12) + rng.normal(0, 1.0)
    return EnvReading(
        noise_dba=float(noise),
        lux=float(daylight + lamps + rng.normal(0, 10)),
        temp_c=float(temp),
        humidity_pct=float(np.clip(hum, 5, 95)),
    )
