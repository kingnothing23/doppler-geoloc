"""Fit the exact Doppler model to measured frequency tracks.

`fit_tracks` fits one or several harmonics of the same flyover jointly:
speed, CPA distance and CPA time are shared, each harmonic gets its own
rest frequency. Harmonics add independent measurements of the same curve,
which matters for faint distant jets where each line alone is noisy.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field

import numpy as np
from scipy.optimize import least_squares

from .physics import received_frequency, initial_guess


@dataclass
class DopplerFit:
    f0_hz: float                 # rest frequency of the strongest tracked line
    speed_ms: float              # ground-relative speed (no wind correction)
    cpa_slant_m: float           # slant distance at closest approach
    t_cpa_emit_s: float          # emission time of CPA (clip time)
    t_cpa_heard_s: float         # when the listener hears f == f0
    sigma: dict                  # 1-sigma uncertainties
    rms_hz: float
    n_points: int
    robust_rms_hz: float
    c_ms: float
    f0_all_hz: list = field(default_factory=list)   # one per fitted track
    warnings: list = field(default_factory=list)
    robust_rms_rel: float = 0.0  # residual / per-line tolerance (<= 1 is OK)

    def ranges(self, k: float = 2.0, floor_rel: float = 0.05) -> dict:
        """Search windows for the candidate search: +-k sigma, with a floor
        of `floor_rel` (model error: wind, non-straight path, temperature)."""
        s = self.sigma
        dv = max(k * s["speed_ms"], floor_rel * self.speed_ms)
        dd = max(k * s["cpa_slant_m"], 2 * floor_rel * self.cpa_slant_m)
        dtc = max(k * s["t_cpa_s"], 1.0)
        return {"speed_ms": [self.speed_ms - dv, self.speed_ms + dv],
                "cpa_slant_m": [max(0.0, self.cpa_slant_m - dd), self.cpa_slant_m + dd],
                "t_cpa_heard_s": [self.t_cpa_heard_s - dtc, self.t_cpa_heard_s + dtc]}

    @property
    def ok(self) -> bool:
        return not self.warnings

    def to_dict(self):
        d = asdict(self)
        d["speed_kt"] = self.speed_ms * 1.943844
        d["speed_kmh"] = self.speed_ms * 3.6
        d["ranges_2sigma"] = self.ranges()
        d["reliable"] = self.ok
        return d


def _model(t, f0, v, d, tc, c):
    return received_frequency(t, f0, v, d, tc, c)


def fit_tracks(tracks, c: float, d_starts=(300, 1000, 3000, 8000),
               res_hz: float = 0.0) -> DopplerFit:
    """Joint robust least squares over one or more tracks (list of
    (t, f, weights) tuples, or objects with .t/.f/.snr_db).

    Params: v, d, t_cpa (shared) + one f0 per track. Multi-start over d,
    the least constrained parameter.
    """
    data = []
    for tr in tracks:
        if isinstance(tr, tuple):
            t, f, w = tr
        else:
            t, f = tr.t, tr.f
            w = 10 ** (np.clip(tr.snr_db, 0, 30) / 20)
        t = np.asarray(t, float)
        f = np.asarray(f, float)
        w = np.ones_like(f) if w is None else np.asarray(w, float)
        data.append((t, f, w / w.mean()))
    # Strongest-supported track drives the initial guess
    main = max(range(len(data)), key=lambda i: data[i][2].sum() * len(data[i][0]))
    f0g, vg, dg, tg = initial_guess(data[main][0], data[main][1], c)
    n = len(data)
    t_all = np.concatenate([d_[0] for d_ in data])

    def unpack(p):
        return p[0], p[1], p[2], p[3:]

    def resid(p):
        v, d, tc, f0s = unpack(p)
        out = []
        for (t, f, w), f0 in zip(data, f0s):
            out.append((_model(t, f0, v, d, tc, c) - f) * np.sqrt(w))
        return np.concatenate(out)

    # per-track f0 guesses: scale main f0 by median frequency ratio
    fmed_main = np.median(data[main][1])
    f0_guess = [f0g * np.median(d_[1]) / fmed_main for d_ in data]
    lo = [3.0, 10.0, t_all.min() - 300] + [0.5 * d_[1].min() for d_ in data]
    hi = [0.9 * c, 60000.0, t_all.max() + 300] + [2.0 * d_[1].max() for d_ in data]
    lo_a, hi_a = np.array(lo), np.array(hi)
    best = None
    for d0 in (dg,) + tuple(d_starts):
        p0 = np.clip([vg, d0, tg] + f0_guess, lo_a + 1e-6, hi_a - 1e-6)
        try:
            r = least_squares(resid, p0, bounds=(lo_a, hi_a), loss="soft_l1",
                              f_scale=0.5, x_scale="jac", max_nfev=3000)
        except Exception:
            continue
        if best is None or r.cost < best.cost:
            best = r
    if best is None:
        raise RuntimeError("Doppler fit failed")

    v, d, tc, f0s = unpack(best.x)
    res = np.concatenate([_model(t, f0, v, d, tc, c) - f
                          for (t, f, _), f0 in zip(data, f0s)])
    w_all = np.concatenate([d_[2] for d_ in data])
    npar = 3 + n
    dof = max(1, len(res) - npar)
    s2 = float(np.sum(w_all * res ** 2) / dof)
    try:
        J = best.jac
        cov = np.linalg.pinv(J.T @ J) * s2
        sd = np.sqrt(np.clip(np.diag(cov), 0, None))
    except Exception:
        sd = np.full(npar, np.nan)
    fit = DopplerFit(
        f0_hz=float(f0s[main]), speed_ms=float(v), cpa_slant_m=float(d),
        t_cpa_emit_s=float(tc), t_cpa_heard_s=float(tc + d / c),
        sigma={"speed_ms": float(sd[0]), "cpa_slant_m": float(sd[1]),
               "t_cpa_s": float(sd[2]), "f0_hz": float(sd[3 + main])},
        rms_hz=float(np.sqrt(np.mean(res ** 2))), n_points=int(len(res)),
        robust_rms_hz=float(1.4826 * np.median(np.abs(res - np.median(res)))),
        c_ms=float(c), f0_all_hz=[float(x) for x in f0s],
    )
    # Per-line tolerance: a 600 Hz harmonic is measured with a larger error
    # in Hz than a 100 Hz fundamental, so each line is judged against its own
    # tolerance max(0.6 Hz, 0.6 % of its frequency, 0.6 x STFT resolution).
    rel = []
    for (t, f, _), f0 in zip(data, f0s):
        tol = max(0.6, 0.006 * float(np.median(f)), 0.6 * res_hz)
        rel.append((_model(t, f0, v, d, tc, c) - f) / tol)
    rel = np.concatenate(rel)
    fit.robust_rms_rel = float(1.4826 * np.median(np.abs(rel - np.median(rel))))
    fit.warnings = quality_warnings(fit, data[main][0], data[main][1], t_all, res_hz)
    return fit


def fit_track(t, f, c: float, weights=None) -> DopplerFit:
    """Single-track convenience wrapper."""
    return fit_tracks([(t, f, weights)], c)


def quality_warnings(fit: DopplerFit, t, f, t_all=None, res_hz: float = 0.0) -> list:
    """Reasons a fit can't be trusted (empty list = OK).
    t, f: main track (sweep direction check); t_all: times of every fitted
    track (coverage checks)."""
    w = []
    s = fit.sigma
    t = np.asarray(t)
    f = np.asarray(f)
    if (fit.speed_ms <= 3.5 or fit.speed_ms >= 0.85 * fit.c_ms
            or fit.cpa_slant_m <= 11 or fit.cpa_slant_m >= 59000):
        w.append("a parameter is stuck at a fit limit")
    if not s["speed_ms"] < 0.3 * fit.speed_ms:
        w.append(f"speed uncertainty too large (±{s['speed_ms']:.0f} m/s)")
    if not s["cpa_slant_m"] < 0.5 * fit.cpa_slant_m:
        w.append(f"distance uncertainty too large (±{s['cpa_slant_m']:.0f} m)")
    # tolerance: 0.6 Hz, 0.6 % of f0, or 0.6x the STFT resolution (1/window)
    if fit.robust_rms_rel > 1.0:
        w.append(f"curve doesn't follow the track (rms {fit.robust_rms_hz:.2f} Hz, "
                 f"{fit.robust_rms_rel:.1f}x tolerance)")
    k = max(3, len(f) // 8)
    drop = float(np.mean(f[:k]) - np.mean(f[-k:]))
    if drop < 0.01 * fit.f0_hz:
        w.append(f"no Doppler down-sweep in the track (start-end = {drop:+.1f} Hz)")
    ta = np.asarray(t if t_all is None else t_all)
    margin = 0.1 * (ta.max() - ta.min())
    if not (ta.min() + margin < fit.t_cpa_heard_s < ta.max() - margin):
        w.append("closest approach is not inside the tracked span")
    # The tone is within ~17% of its plateaus at +-1.2 d/v from CPA. A track
    # that stops short of that on either side is a fragment of the sweep:
    # speed and distance then trade off and the fit can be confidently wrong.
    tau = fit.cpa_slant_m / max(fit.speed_ms, 1.0)
    before = fit.t_cpa_heard_s - ta.min()
    after = ta.max() - fit.t_cpa_heard_s
    if min(before, after) < 1.2 * tau:
        w.append(f"track covers only part of the sweep ({before:.0f} s before / "
                 f"{after:.0f} s after CPA, need {1.2*tau:.0f} s each side)")
    # The steep middle (|t - CPA| < tau) must be observed, not bridged: an
    # aircraft is loudest at CPA, so a hole exactly there means the "sweep"
    # is two unrelated steady tones joined across a gap.
    ts = np.sort(ta)
    near = ts[(ts > fit.t_cpa_heard_s - 1.5 * tau) & (ts < fit.t_cpa_heard_s + 1.5 * tau)]
    edges = np.concatenate([[fit.t_cpa_heard_s - tau], near, [fit.t_cpa_heard_s + tau]])
    edges = np.clip(edges, fit.t_cpa_heard_s - tau, fit.t_cpa_heard_s + tau)
    hole = float(np.max(np.diff(np.sort(edges)))) if len(edges) > 1 else 2 * tau
    if hole > max(1.0 * tau, 3.0):   # some fading at CPA is normal: smoothing smears the steep part
        w.append(f"steep part of the curve not observed ({hole:.0f} s hole around CPA)")
    # Density: a few stray points must not count as "covering" a region.
    uniq = np.unique(np.round(ts, 3))
    if len(uniq) > 3:
        dt = float(np.median(np.diff(uniq)))
        tc = fit.t_cpa_heard_s
        for name, a, b in (("before CPA", tc - 2.5 * tau, tc - 0.5 * tau),
                           ("around CPA", tc - tau, tc + tau),
                           ("after CPA", tc + 0.5 * tau, tc + 2.5 * tau)):
            n_exp = max(1.0, (b - a) / dt)
            frac = np.sum((uniq >= a) & (uniq <= b)) / n_exp
            if frac < 0.25:
                w.append(f"too little of the line detected {name} ({100*frac:.0f}% of frames)")
                break
    return w


def aircraft_like(fit: DopplerFit) -> bool:
    """Speed/distance plausible for an aircraft rather than street traffic.
    (Slowest fixed-wing approach ~25 m/s; helicopters can be slower.)"""
    return fit.speed_ms >= 25.0 and fit.cpa_slant_m >= 100.0
