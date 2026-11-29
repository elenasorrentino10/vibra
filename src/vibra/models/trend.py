"""Hours left before the health index crosses the alarm line.

A straight line fitted to the recent health values, extrapolated to 50. It is a
first estimate to plan an intervention, not a remaining-useful-life model: real
degradation is rarely linear. The estimate is shown only when the downward
trend is statistically clear (p < 0.001) and steeper than one point per hour,
so normal noise on a healthy machine does not produce a countdown.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import linregress

ALARM_HEALTH = 50.0
MIN_SLOPE = -1.0  # health points per hour
MAX_P = 0.001


def hours_to_alarm(hours: np.ndarray, health: np.ndarray, min_points: int = 12) -> float | None:
    hours, health = np.asarray(hours, float), np.asarray(health, float)
    if len(hours) < min_points or np.ptp(hours) <= 0:
        return None
    current = float(np.median(health[-5:]))
    if current <= ALARM_HEALTH:
        return 0.0
    fit = linregress(hours, health)
    if fit.slope > MIN_SLOPE or fit.pvalue > MAX_P:
        return None
    return (current - ALARM_HEALTH) / -fit.slope
