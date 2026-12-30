"""Flyover acoustics: exact Doppler curve for a straight, constant-speed pass.

Geometry (receiver at origin):
    aircraft position at emission time te:  along-track x = v * (te - t_cpa),
    perpendicular (slant) offset d = CPA slant distance.
    r(te) = sqrt(d^2 + v^2 (te - t_cpa)^2)

A sound emitted at te is received at tr = te + r(te)/c. Inverting that
relation is a quadratic with a closed-form solution, so no iteration is
needed. Received frequency for a moving source / stationary receiver:

    f(tr) = f0 * c / (c + v_r(te)),    v_r = dr/dte = v^2 (te - t_cpa) / r

t_cpa is the *emission* time of closest approach. The listener hears CPA
(f == f0) at t_cpa + d/c.
"""
from __future__ import annotations

import numpy as np


def speed_of_sound(temp_c: float = 15.0) -> float:
    """Speed of sound in dry air (m/s)."""
    return 331.3 * np.sqrt(1.0 + temp_c / 273.15)


def emission_time(tr, t_cpa, v, d, c):
    """Emission time te for each reception time tr (closed form)."""
    T = np.asarray(tr, dtype=float) - t_cpa
    a = c * c - v * v
    disc = c * c * v * v * T * T + d * d * a
    tau = (c * c * T - np.sqrt(disc)) / a
    return t_cpa + tau


def received_frequency(tr, f0, v, d, t_cpa, c):
    """Exact received frequency f(tr) for a straight, constant-speed flyover."""
    te = emission_time(tr, t_cpa, v, d, c)
    tau = te - t_cpa
    r = np.sqrt(d * d + v * v * tau * tau)
    v_r = v * v * tau / r
    return f0 * c / (c + v_r)


def slant_range(tr, v, d, t_cpa, c):
    """Source-receiver distance at the emission time for each reception time."""
    te = emission_time(tr, t_cpa, v, d, c)
    tau = te - t_cpa
    return np.sqrt(d * d + v * v * tau * tau)


def initial_guess(t, f, c):
    """Rough (f0, v, d, t_cpa) from asymptotes and the slope at f0.

    f_hi = f0 c/(c-v), f_lo = f0 c/(c+v)  ->  f0 = 2 f_hi f_lo/(f_hi+f_lo),
    v = c (f_hi-f_lo)/(f_hi+f_lo).  At CPA df/dt ~= -f0 v^2 / (c d).
    """
    t = np.asarray(t)
    f = np.asarray(f)
    n = len(f)
    k = max(3, n // 8)
    f_hi = np.median(f[:k])
    f_lo = np.median(f[-k:])
    if f_hi <= f_lo:  # not a clean down-sweep; fall back
        f_hi, f_lo = f.max(), f.min()
    f0 = 2 * f_hi * f_lo / (f_hi + f_lo)
    v = c * (f_hi - f_lo) / (f_hi + f_lo)
    v = float(np.clip(v, 15.0, 0.8 * c))
    i = int(np.argmin(np.abs(f - f0)))
    lo, hi = max(0, i - 3), min(n, i + 4)
    if hi - lo >= 3:
        slope = np.polyfit(t[lo:hi], f[lo:hi], 1)[0]
    else:
        slope = -1.0
    d = -f0 * v * v / (c * slope) if slope < 0 else 500.0
    d = float(np.clip(d, 30.0, 20000.0))
    t_cpa = float(t[i] - d / c)
    return float(f0), v, d, t_cpa
