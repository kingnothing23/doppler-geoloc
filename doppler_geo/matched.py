"""Matched-filter localisation: score the spectrogram directly along the
Doppler curves that real (ADS-B) aircraft would have produced at each
candidate place -- no prior detection step.

Why log-frequency: an aircraft tone heard at receiver R is
    f(t) = f0 * g_R(t),   g_R = c / (c + v_r)     (geometry only)
so  ln f(t) = ln f0 + ln g_R(t). On a log-frequency axis the unknown rest
frequency f0 is a pure vertical shift: summing the spectrogram along
ln g_R(t) for every shift at once tests every f0 in one pass.

Score per (receiver, aircraft, clock offset):
    profile[b] = mean over frames of L[b + ln g(t)/dlog, t]   (b = ln f0 bin)
    z = (max(profile) - median(profile)) / robust std(profile)
A curve that matches an audible aircraft gives a high, isolated peak; an
inaudible aircraft or a wrong place gives the maximum of noise (z ~ 3-4).
Places are ranked by  sum over aircraft of max(0, z - z0): inaudible
aircraft add nothing, and nothing has to be "detected" first.

Confidence: the same search with the ADS-B time-shifted (aircraft that
were not there) gives the score noise alone reaches.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import spectro
from .geo import Trajectory


@dataclass
class LogSpec:
    t: np.ndarray        # frame times (clip s)
    logf: np.ndarray     # ln(Hz) of each row
    L: np.ndarray        # (nb, nt) evidence, dB above local spectrum, clipped
    dlog: float


def log_spectrogram(x, fs, fmin=50.0, fmax=2500.0, win_s=1.0, hop_s=0.5,
                    smooth_s=2.0, dlog=0.004, cap_z=6.0, line_hz=8.0) -> LogSpec:
    """Line-enhanced spectrogram resampled to a log-frequency axis.
    Rows wider than a linear bin take the max over their linear bins (keeps
    thin lines), narrower rows take the nearest linear bin."""
    S = spectro.compute(x, fs, win_s=win_s, hop_s=hop_s, fmin=fmin * 0.9,
                        fmax=min(fmax * 1.05, fs / 2 * 0.98), smooth_s=smooth_s,
                        bg_s=60.0, line_hz=line_hz)
    Lin = S.line.astype(np.float32)        # dB vs local spectrum, ~0 mean, NOT clipped
    logf = np.arange(np.log(fmin), np.log(min(fmax, S.f[-1])), dlog)
    lo = np.searchsorted(S.f, np.exp(logf - dlog / 2))
    lo = np.clip(lo, 0, len(S.f) - 1)
    # contiguous starts for reduceat (max over [lo_i, lo_{i+1}) )
    starts = np.maximum.accumulate(lo)
    L = np.maximum.reduceat(Lin, starts, axis=0)
    # rows sharing a start (narrower than a bin) just repeat that bin: fine
    # Max-pooling makes wide (high-frequency) rows noisier on average: put
    # every row on the same footing (robust z-score over time), so a row is
    # only "high" where it is unusually high for itself.
    med = np.median(L, axis=1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(L - med), axis=1, keepdims=True) + 1e-3
    L = np.clip((L - med) / mad, -3.0, cap_z)
    return LogSpec(t=S.t, logf=logf, L=L.astype(np.float32), dlog=dlog)


def heard_log_ratio(traj: Trajectory, tr_abs, R, c, iters=4, max_range_m=12000.0):
    """ln g(t) and validity for receivers R (k,3) at absolute reception
    times tr_abs (m,). Valid = trajectory covers the emission time and the
    slant range is below max_range_m."""
    tr = np.asarray(tr_abs, float)[None, :]
    k = R.shape[0]
    pos, _, valid = traj.at(np.broadcast_to(tr, (k, tr.shape[1])))
    te = tr - np.linalg.norm(pos - R[:, None, :], axis=-1) / c
    for _ in range(iters):
        pos, vel, valid = traj.at(te)
        te = tr - np.linalg.norm(pos - R[:, None, :], axis=-1) / c
    pos, vel, valid = traj.at(te)
    d = pos - R[:, None, :]
    rng = np.maximum(np.linalg.norm(d, axis=-1), 1.0)
    vr = np.einsum("kmi,kmi->km", d, vel) / rng
    with np.errstate(invalid="ignore", divide="ignore"):
        lg = np.log(c / (c + vr))
    ok = np.isfinite(lg) & (np.abs(vr) < 0.6 * c)       # ADS-B glitches -> absurd speeds
    lg = np.where(ok, lg, 0.0)
    return lg, valid & ok & (rng <= max_range_m), rng


try:
    import numba as _nb

    @_nb.njit(parallel=True, fastmath=True, cache=True)
    def _profiles_kernel(LT, frames, off, w, b_lo, nb):
        K, m = off.shape
        nrow = LT.shape[1]
        prof = np.zeros((K, nb), np.float32)
        for k in _nb.prange(K):
            for j in range(m):
                wk = w[k, j]
                if wk == 0.0:
                    continue
                f = frames[j]
                r0 = b_lo + off[k, j]
                lo = max(0, -r0)
                hi = min(nb, nrow - r0)
                for b in range(lo, hi):
                    prof[k, b] += LT[f, r0 + b] * wk
        return prof
except ImportError:          # numba is optional: pure numpy fallback below
    _profiles_kernel = None


def _LT(LS):
    if getattr(LS, "_LT", None) is None:
        LS._LT = np.ascontiguousarray(LS.L.T)
    return LS._LT


def curve_profiles(LS: LogSpec, frames, lg, valid, b_lo, b_hi, w=None):
    """profile[k, b] = weighted mean_j L[b + off_kj, frames_j] over valid
    frames. frames (m,) frame indices; lg/valid/w (k, m); bases in [b_lo, b_hi)."""
    k, m = lg.shape
    off = np.rint(lg / LS.dlog).astype(np.int32)                 # (k, m)
    bases = np.arange(b_lo, b_hi, dtype=np.int32)                 # (nb,)
    nb_tot = LS.L.shape[0]
    w = np.where(valid, 1.0 if w is None else w, 0.0).astype(np.float32)
    if _profiles_kernel is not None:
        prof = _profiles_kernel(_LT(LS), np.asarray(frames, np.int64), off, w, int(b_lo), len(bases))
        return prof / np.maximum(w.sum(1), 1e-6)[:, None], valid.sum(1)
    prof = np.zeros((k, len(bases)), np.float32)
    for j in range(m):
        rows = bases[None, :] + off[:, j:j + 1]                   # (k, nb)
        ok = (rows >= 0) & (rows < nb_tot)
        vals = LS.L[np.clip(rows, 0, nb_tot - 1), frames[j]]
        prof += np.where(ok, vals, 0.0) * w[:, j:j + 1]
    return prof / np.maximum(w.sum(1), 1e-6)[:, None], valid.sum(1)


def contrast(prof, dlog, rel=0.08):
    """Evidence along the curve minus evidence along parallel curves +-rel
    away in frequency (off-source control): broadband or messy structure
    fills the neighbours too and cancels; a real line follows only its own
    curve."""
    s = max(2, int(round(np.log1p(rel) / dlog)))
    pad = np.pad(prof, ((0, 0), (s, s)), mode="edge")
    return prof - 0.5 * (pad[:, :-2 * s] + pad[:, 2 * s:])


def peak_z(prof):
    med = np.median(prof, axis=1, keepdims=True)
    mad = 1.4826 * np.median(np.abs(prof - med), axis=1, keepdims=True) + 1e-6
    i = np.argmax(prof, axis=1)
    z = (prof[np.arange(len(prof)), i] - med[:, 0]) / mad[:, 0]
    return z, i


@dataclass
class MFResult:
    score: np.ndarray        # (k, n_dt) combined score
    zmax: np.ndarray         # (k, n_dt, n_ac) per-aircraft z
    f0: np.ndarray           # (k, n_dt, n_ac) best rest frequency (Hz)
    dts: np.ndarray
    ac: list                 # aircraft indices used
    penalty: np.ndarray = None   # (k, n_dt) silence-constraint penalty
    n_silent: np.ndarray = None  # (k, n_dt) tonal aircraft expected but not heard


def search(LS: LogSpec, trajs, ac_idx, R, clip0, c, dts, z0=5.0, f0_range=(60, 1500),
           window_s=150.0, max_range_m=12000.0, min_frames=30, near_m=1500.0, shape=True,
           weights=None, tonal=None, silence_m=0.0, z_sil=5.0, lam_sil=1.0, range_weight="rel",
           shape_mode="reverse", log=print):
    """Matched-filter scores for receivers R (k,3), aircraft ac_idx, clock
    offsets dts. Frames used for an aircraft: within window_s of the time it
    is closest to the search centre (mean of R).

    weights   per-pass weight of its evidence (e.g. by engine class: props and
              helicopters 1, jets 0.3)
    tonal     per-pass bool: aircraft expected to give clear lines (props,
              turboprops, helicopters)
    silence_m silence constraint (colsto): if > 0, a tonal aircraft passing
              within silence_m of a candidate receiver, fully inside the
              recording, MUST show up; if its z stays below z_sil the
              candidate is penalised by lam_sil * (z_sil - z).
    """
    k = R.shape[0]
    na = len(ac_idx)
    weights = np.ones(na) if weights is None else np.asarray(weights, float)
    tonal = np.zeros(na, bool) if tonal is None else np.asarray(tonal, bool)
    penalty = np.zeros((k, len(dts)), np.float32)
    n_sil = np.zeros((k, len(dts)), np.int16)
    b_lo = max(0, int(np.searchsorted(LS.logf, np.log(f0_range[0]))))
    b_hi = int(np.searchsorted(LS.logf, np.log(f0_range[1])))
    center = R.mean(0)
    zmax = np.zeros((k, len(dts), len(ac_idx)), np.float32)
    f0 = np.zeros((k, len(dts), len(ac_idx)), np.float32)
    t_clip0, t_clip1 = LS.t[0], LS.t[-1]
    for ai, a in enumerate(ac_idx):
        if isinstance(a, tuple):            # (trajectory index, pass time abs)
            a, tc_abs = a
            tj = trajs[a]
        else:
            tj = trajs[a]
            # time of closest approach to the centre (emission ~ reception here)
            dd = np.linalg.norm(tj.p - center[None, :], axis=1)
            tc_abs = tj.t[np.argmin(dd)] + dd.min() / c
        # Doppler curves are computed once on an absolute-time grid covering
        # every clock offset, then interpolated for each offset (cheap).
        # skip at once a pass with too few frames for any clock offset (gaps
        # between clips, or outside the recording)
        lo_c = tc_abs - clip0 - float(np.max(dts)) - window_s
        hi_c = tc_abs - clip0 - float(np.min(dts)) + window_s
        if np.count_nonzero((LS.t >= lo_c) & (LS.t <= hi_c)) < min_frames:
            continue
        hop = float(np.median(np.diff(LS.t[:50]))) if len(LS.t) > 1 else 1.0
        dmin, dmax = float(np.min(dts)), float(np.max(dts))
        hop = max(hop, 1.0)          # curve grid; interpolated per offset
        tg = np.arange(tc_abs - window_s - 2 * hop, tc_abs + window_s + 2 * hop + 1e-9, hop)
        G, GV, GR = heard_log_ratio(tj, tg, R, c, max_range_m=max_range_m)
        GV = GV.astype(np.float32)
        for di, dt in enumerate(dts):
            tc_clip = tc_abs - clip0 - dt
            sel = np.where((LS.t >= tc_clip - window_s) & (LS.t <= tc_clip + window_s))[0]
            if len(sel) < min_frames or LS.t[sel[0]] > t_clip1 or LS.t[sel[-1]] < t_clip0:
                continue
            tr_abs = clip0 + dt + LS.t[sel]
            u = np.clip((tr_abs - tg[0]) / hop, 0, len(tg) - 1.000001)
            i0 = u.astype(np.int64)
            fr = (u - i0)[None, :]
            lg = (1 - fr) * G[:, i0] + fr * G[:, i0 + 1]
            rng = (1 - fr) * GR[:, i0] + fr * GR[:, i0 + 1]
            valid = (GV[:, i0] * GV[:, i0 + 1]) > 0
            # nearer = louder: weight frames by expected amplitude (1/r),
            # capped so the few frames right at CPA don't dominate
            if range_weight == "rel":
                # relative to this pass's own closest approach: a close, fast
                # pass is heard only for seconds, a far one for minutes, and
                # averaging a 12-s event over 300 s would drown it
                rmin_k = np.where(valid, rng, np.inf).min(1, keepdims=True)
                w = np.where(np.isfinite(rmin_k), rmin_k / rng, 0.0)
            else:
                w = np.minimum(1.0, near_m / rng)
            prof, n = curve_profiles(LS, sel, lg, valid, b_lo, b_hi, w)
            if shape == "flat" or shape is True and shape_mode == "flat":
                # shape control: same frames, same weights, but a FLAT curve at
                # the curve's median frequency. A stationary tone (hum, engine
                # run-up, far aircraft) fills both and cancels; only the
                # Doppler swing predicted for this receiver earns credit.
                # Drawback: it also cancels the long plateau after a close pass.
                lgm = np.median(np.where(valid, lg, np.nan), axis=1)
                lgf = np.broadcast_to(np.nan_to_num(lgm)[:, None], lg.shape)
                pf, _ = curve_profiles(LS, sel, lgf, valid, b_lo, b_hi, w)
                prof = prof - pf
            elif shape:
                # shape control, time-reversed version: same frames, the
                # predicted curve played backwards (a rising chirp). A
                # stationary tone crosses both curves equally and cancels; a
                # real flyover (high plateau, fall, low plateau) only matches
                # the forward curve.
                pr, _ = curve_profiles(LS, sel, lg[:, ::-1], valid[:, ::-1], b_lo, b_hi, w[:, ::-1])
                prof = prof - pr
            z, ib = peak_z(contrast(prof, LS.dlog))
            z[n < min_frames] = 0.0
            zmax[:, di, ai] = z
            f0[:, di, ai] = np.exp(LS.logf[b_lo + ib])
            if silence_m > 0 and tonal[ai] and \
                    t_clip0 <= tc_clip - 30 and t_clip1 >= tc_clip + 30:
                rmin = np.where(valid, rng, np.inf).min(1)
                must = (rmin < silence_m) & (n >= min_frames)
                pen = lam_sil * np.clip(z_sil - z, 0, z_sil)
                penalty[:, di] += np.where(must, pen, 0.0)
                n_sil[:, di] += must & (z < z_sil)
    score = (np.clip(zmax - z0, 0, None) * weights[None, None, :]).sum(2) - penalty
    return MFResult(score=score, zmax=zmax, f0=f0, dts=np.asarray(dts), ac=list(ac_idx),
                    penalty=penalty, n_silent=n_sil)


def aircraft_near(trajs, center_xyz, t_abs_lo, t_abs_hi, max_dist_m):
    out = []
    for i, tj in enumerate(trajs):
        s = (tj.t >= t_abs_lo) & (tj.t <= t_abs_hi)
        if s.sum() < 10:
            continue
        d = np.linalg.norm(tj.p[s] - center_xyz[None, :], axis=1)
        if d.min() <= max_dist_m:
            out.append(i)
    return out


def passes_near(trajs, center_xyz, t_abs_lo, t_abs_hi, max_dist_m, c=340.0, min_gap_s=120.0):
    """All separate passes (local minima of distance to the centre, below
    max_dist_m) inside [t_abs_lo, t_abs_hi]. Aircraft flying circuits give
    several passes. Returns [(traj index, heard CPA time abs, min dist m)]."""
    out = []
    for i, tj in enumerate(trajs):
        s = np.where((tj.t >= t_abs_lo) & (tj.t <= t_abs_hi))[0]
        if len(s) < 10:
            continue
        d = np.linalg.norm(tj.p[s] - center_xyz[None, :], axis=1)
        near = d <= max_dist_m
        if not near.any():
            continue
        # split the near samples into runs separated by > min_gap_s
        idx = np.where(near)[0]
        cuts = np.where(np.diff(tj.t[s][idx]) > min_gap_s)[0]
        for run in np.split(idx, cuts + 1):
            # a run can still hold a circuit: take local minima spaced >= min_gap_s
            dr = d[run]
            order = np.argsort(dr)
            taken = []
            for j in order:
                tj_t = tj.t[s][run[j]]
                if all(abs(tj_t - tt) >= min_gap_s for tt, _ in taken):
                    # must be a genuine local minimum, not a run edge
                    if 0 < j < len(run) - 1 or len(run) == 1 or dr[j] < 0.5 * max_dist_m:
                        taken.append((tj_t, dr[j]))
            for tt, dm in taken:
                out.append((i, float(tt + dm / c), float(dm)))
    return out
