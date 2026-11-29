"""Operator well-being: noise, light, temperature and humidity at the workstation.

This is the Industry 5.0 part of vibra: the same platform that watches the machine
also watches the conditions of the person working next to it.

Noise thresholds are the exposure action values of the EU noise directive
2003/10/EC (in Italy, D.Lgs. 81/2008, Title VIII): 80 dB(A) lower action value,
85 dB(A) upper action value, 87 dB(A) limit, all as daily exposure LEX,8h.
The directive's limit also accounts for hearing protection; here we only look
at the ambient level.

Light and climate defaults are typical comfort values, not legal limits:
check EN 12464-1 for the illuminance required by the specific task, and ISO 7730
for thermal comfort. All values are configurable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

OK, WARN, ALERT = "ok", "warn", "alert"
_RANK = {OK: 0, WARN: 1, ALERT: 2}


@dataclass(frozen=True)
class Thresholds:
    noise_lower_action_dba: float = 80.0
    noise_upper_action_dba: float = 85.0
    noise_limit_dba: float = 87.0
    min_lux: float = 300.0
    temp_range_c: tuple[float, float] = (18.0, 26.0)
    humidity_range_pct: tuple[float, float] = (30.0, 70.0)


def worst(*statuses: str) -> str:
    return max(statuses, key=_RANK.get)


def lex_8h(levels_dba: np.ndarray, durations_h: np.ndarray | float) -> float:
    """Daily noise exposure normalised to 8 hours (energy average, as in ISO 9612)."""
    levels = np.asarray(levels_dba, float)
    dur = np.broadcast_to(np.asarray(durations_h, float), levels.shape)
    energy = np.sum(dur * 10 ** (levels / 10))
    return float(10 * np.log10(energy / 8.0)) if energy > 0 else float("-inf")


def noise_status(lex: float, th: Thresholds = Thresholds()) -> str:
    if lex >= th.noise_upper_action_dba:
        return ALERT
    return WARN if lex >= th.noise_lower_action_dba else OK


def evaluate(
    lex: float, lux: float, temp_c: float, humidity: float, th: Thresholds = Thresholds(),
    occupied: bool = True,
) -> dict[str, str]:
    """Status per dimension plus the overall (worst) status.

    Light and climate matter only while people are at work; noise exposure is a
    daily dose, so it is always evaluated.
    """
    lo, hi = th.temp_range_c
    hlo, hhi = th.humidity_range_pct
    s = {
        "noise": noise_status(lex, th),
        "light": OK if not occupied or lux >= th.min_lux else WARN,
        "temperature": OK if not occupied or lo <= temp_c <= hi else WARN,
        "humidity": OK if not occupied or hlo <= humidity <= hhi else WARN,
    }
    s["overall"] = worst(*s.values())
    return s
