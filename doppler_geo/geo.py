"""Stage 2: where could the microphone have been?

For each candidate ground point, predict the Doppler curve each real
aircraft (ADS-B trajectory) would have produced there, and compare it with
the measured frequency tracks.

Forward model (stationary receiver R, source on a real 3-D trajectory P(t)):
    emission time te solves  tr = te + |P(te) - R| / c   (fixed point)
    radial speed  v_r = (P(te) - R) . V(te) / |P(te) - R|
    heard freq    f(tr) = f0 * c / (c + v_r)
The trajectory may turn, climb and change speed: nothing is assumed straight.

Unknowns per candidate point:
    f0 per track          solved in closed form (least squares, linear in f0)
    clock offset dT       shared by ALL events ("locked": the measured time
                          gaps between events are kept exactly), searched
                          over a window when the recording's start time is
                          only roughly known
    which aircraft        each event picks its best-matching aircraft
Score = robust RMS of frequency residuals (Hz) summed over events; lower is
better.

Heights: everything is in metres above mean sea level (AMSL).
ADS-B geoaltitude is GNSS height above the WGS84 ellipsoid -> subtract the
geoid undulation N (about +46 m in south-east England, +48 to +50 m in
France/Belgium). The receiver is at ground elevation + 1.5 m.
"""
from __future__ import annotations

import csv
import gzip
from dataclasses import dataclass, field

import numpy as np

R_EARTH = 6371008.8


@dataclass
class Frame:
    """Local tangent-plane coordinates (x east, y north, metres). Fine for
    a few tens of km."""
    lat0: float
    lon0: float

    def to_xy(self, lat, lon):
        lat = np.asarray(lat, float)
        lon = np.asarray(lon, float)
        x = np.radians(lon - self.lon0) * R_EARTH * np.cos(np.radians(self.lat0))
        y = np.radians(lat - self.lat0) * R_EARTH
        return x, y

    def to_ll(self, x, y):
        lat = self.lat0 + np.degrees(np.asarray(y) / R_EARTH)
        lon = self.lon0 + np.degrees(np.asarray(x) / (R_EARTH * np.cos(np.radians(self.lat0))))
        return lat, lon


@dataclass
class Trajectory:
    icao24: str
    callsign: str
    t: np.ndarray          # 1-s grid (Unix s)
    p: np.ndarray          # (n, 3) x, y, z AMSL (m), smoothed
    v: np.ndarray          # (n, 3) velocity (m/s)
    onground: np.ndarray   # bool per grid step
    n_raw: int = 0

    def at(self, te):
        """Positions and velocities at arbitrary times (linear interp).
        Returns (pos (...,3), vel (...,3), valid mask)."""
        te = np.asarray(te, float)
        flat = te.ravel()
        valid = (flat >= self.t[0]) & (flat <= self.t[-1])
        pos = np.stack([np.interp(flat, self.t, self.p[:, k]) for k in range(3)], -1)
        vel = np.stack([np.interp(flat, self.t, self.v[:, k]) for k in range(3)], -1)
        return pos.reshape(te.shape + (3,)), vel.reshape(te.shape + (3,)), valid.reshape(te.shape)


def _smooth(y, w):
    if w <= 1 or len(y) < w:
        return y
    k = np.ones(w) / w
    pad = w // 2
    yp = np.concatenate([np.full(pad, y[0]), y, np.full(w - 1 - pad, y[-1])])
    return np.convolve(yp, k, mode="valid")


def load_adsb(path: str, frame: Frame, geoid_m: float, t_range=None,
              smooth_s: int = 5, min_points: int = 20) -> list[Trajectory]:
    """Read fetch_adsb.py output into smoothed per-aircraft trajectories.

    - stale repeats (same position as the previous message) are dropped
    - missing geoaltitude is filled from baroaltitude + that aircraft's
      median (geo - baro) offset
    - resampled to 1 s, light moving-average smoothing (ADS-B positions are
      quantised), velocity from the smoothed positions
    """
    opener = gzip.open if path.endswith(".gz") else open
    raw = {}
    with opener(path, "rt", newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                t = int(float(r["time"]))
            except (TypeError, ValueError):
                continue
            if t_range and not (t_range[0] <= t <= t_range[1]):
                continue
            if not r["lat"] or not r["lon"]:
                continue
            raw.setdefault(r["icao24"], []).append(r)
    out = []
    for icao, rows in raw.items():
        # exact time of the position fix (lastposupdate) when available: the
        # state-vector 'time' can be several seconds after the fix
        def tfix(r):
            lp = r.get("lastposupdate")
            try:
                return float(lp) if lp else float(r["time"])
            except ValueError:
                return float(r["time"])
        rows.sort(key=tfix)
        t, lat, lon, geo, baro, gnd = [], [], [], [], [], []
        last = None
        for r in rows:
            key = (r["lat"], r["lon"])
            tt = tfix(r)
            if key == last or (t and tt <= t[-1] + 0.05):
                continue
            last = key
            t.append(tt)
            lat.append(float(r["lat"]))
            lon.append(float(r["lon"]))
            geo.append(float(r["geoaltitude"]) if r["geoaltitude"] else np.nan)
            baro.append(float(r["baroaltitude"]) if r["baroaltitude"] else np.nan)
            gnd.append(r["onground"].strip().lower() == "true")
        if len(t) < min_points:
            continue
        t = np.array(t, float)
        geo = np.array(geo)
        baro = np.array(baro)
        both = np.isfinite(geo) & np.isfinite(baro)
        if np.isnan(geo).any():
            off = np.median(geo[both] - baro[both]) if both.any() else np.nan
            geo = np.where(np.isfinite(geo), geo, baro + off)
        ok = np.isfinite(geo)
        if ok.sum() < min_points:
            continue
        t, geo = t[ok], geo[ok]
        lat = np.array(lat)[ok]
        lon = np.array(lon)[ok]
        gnd = np.array(gnd)[ok]
        x, y = frame.to_xy(lat, lon)
        z = geo - geoid_m
        tg = np.arange(t[0], t[-1] + 1, 1.0)
        # don't bridge long gaps: mark grid steps far from any real point
        near = np.interp(tg, t, np.arange(len(t)))
        gap = np.minimum(np.abs(tg - t[np.floor(near).astype(int)]),
                         np.abs(t[np.ceil(near).astype(int)] - tg))
        P = np.stack([_smooth(np.interp(tg, t, q), smooth_s) for q in (x, y, z)], -1)
        V = np.gradient(P, tg, axis=0)
        V = np.stack([_smooth(V[:, k], smooth_s) for k in range(3)], -1)
        bad = gap > 30
        if bad.any():   # keep the longest well-sampled stretch
            idx = np.where(~bad)[0]
            if len(idx) < min_points:
                continue
            splits = np.where(np.diff(idx) > 1)[0]
            segs = np.split(idx, splits + 1)
            seg = max(segs, key=len)
            tg, P, V = tg[seg], P[seg], V[seg]
        og = np.interp(tg, t, gnd.astype(float)) > 0.5
        cs = next((r["callsign"].strip() for r in rows if r["callsign"].strip()), "")
        out.append(Trajectory(icao, cs, tg, P, V, og, n_raw=len(t)))
    return out


def predicted_shape(traj: Trajectory, tr: np.ndarray, R: np.ndarray, c: float,
                    iters: int = 4):
    """g(tr) = c / (c + v_r) for receivers R (k,3) at reception times tr (m,).
    Returns g (k, m) and valid mask (k, m)."""
    tr = np.asarray(tr, float)[None, :]                       # (1, m)
    pos, _, valid = traj.at(np.broadcast_to(tr, (R.shape[0], tr.shape[1])))
    te = tr - np.linalg.norm(pos - R[:, None, :], axis=-1) / c
    for _ in range(iters):
        pos, vel, valid = traj.at(te)
        d = pos - R[:, None, :]
        rng = np.linalg.norm(d, axis=-1)
        te = tr - rng / c
    pos, vel, valid = traj.at(te)
    d = pos - R[:, None, :]
    rng = np.maximum(np.linalg.norm(d, axis=-1), 1.0)
    vr = np.einsum("kmi,kmi->km", d, vel) / rng
    return c / (c + vr), valid


def track_residual(g, valid, f, w=None):
    """Closed-form best f0 per receiver, then robust RMS residual (Hz).
    g, valid: (k, m); f: (m,). Receivers with < 70 % valid points -> inf."""
    gv = np.where(valid, g, 0.0)
    w = np.ones_like(f) if w is None else w
    f0 = (gv * f * w).sum(1) / np.maximum((gv * gv * w).sum(1), 1e-12)
    res = np.where(valid, f[None, :] - f0[:, None] * g, np.nan)
    # robust RMS: 1.4826 * MAD around 0 (the f0 fit already centres it)
    rr = 1.4826 * np.nanmedian(np.abs(res), axis=1)
    frac = valid.mean(1)
    rr[frac < 0.7] = np.inf
    return rr, f0


@dataclass
class EventData:
    name: str
    tracks: list            # list of (t_clip (m,), f (m,), w (m,))
    t_cpa_clip: float


@dataclass
class SearchResult:
    xs: np.ndarray
    ys: np.ndarray
    score: np.ndarray       # (ny, nx) summed robust RMS (Hz)
    best_dt: np.ndarray     # (ny, nx)
    best_ac: list           # per event: (ny, nx) index into trajectories
    trajs: list
    extra: dict = field(default_factory=dict)


def candidates_for_event(trajs, ev: EventData, t_abs_cpa: float, center_xy,
                         max_range_m: float, dt_window: float):
    """Aircraft that were within max_range of the search area around the
    event time (cheap pre-filter)."""
    keep = []
    for i, tj in enumerate(trajs):
        lo, hi = t_abs_cpa - dt_window - 120, t_abs_cpa + dt_window + 120
        sel = (tj.t >= lo) & (tj.t <= hi)
        if sel.sum() < 10:
            continue
        d = np.hypot(tj.p[sel, 0] - center_xy[0], tj.p[sel, 1] - center_xy[1])
        if d.min() <= max_range_m:
            keep.append(i)
    return keep


def _decimate(tc, f, w, max_pts):
    if len(tc) <= max_pts:
        return tc, f, w
    idx = np.linspace(0, len(tc) - 1, max_pts).round().astype(int)
    return tc[idx], f[idx], (None if w is None else w[idx])


def search_points(trajs, events, clip_start_utc, R, c, dts, cand=None,
                  max_pts=60, log=print):
    """Score receivers R (k,3) for every clock offset in dts.
    Returns total (n_dt, k) and per-event best aircraft (n_dt, k)."""
    k = R.shape[0]
    total = None
    per_ev_ac = []
    for e_i, ev in enumerate(events):
        tracks = [_decimate(np.asarray(tc), np.asarray(f), w, max_pts)
                  for (tc, f, w) in ev.tracks]
        ev_best = np.full((len(dts), k), np.inf)
        ev_ac = np.full((len(dts), k), -1, dtype=int)
        ac_list = list(cand[e_i]) if cand else list(range(len(trajs)))
        for a in ac_list:
            tj = trajs[a]
            for d_i, dt in enumerate(dts):
                sc = np.zeros(k)
                for (tc, f, w) in tracks:
                    tr = clip_start_utc + tc + dt
                    if tr[-1] < tj.t[0] or tr[0] > tj.t[-1]:
                        sc[:] = np.inf
                        break
                    g, valid = predicted_shape(tj, tr, R, c)
                    rr, _ = track_residual(g, valid, f, w)
                    sc += rr
                better = sc < ev_best[d_i]
                ev_best[d_i][better] = sc[better]
                ev_ac[d_i][better] = a
        total = ev_best if total is None else total + ev_best
        per_ev_ac.append(ev_ac)
        log(f"  event {ev.name}: {len(ac_list)} aircraft x {len(dts)} clock offsets x {k} points")
    return total, per_ev_ac


def grid_search(trajs, events, clip_start_utc, xs, ys, ground_m, c, dts,
                cand=None, rx_height=1.5, mask=None, max_pts=60, log=print):
    """Score every grid point (optionally only where mask is True) for every
    clock offset; keep the best offset per point."""
    X, Y = np.meshgrid(xs, ys)
    Z = (np.full(X.shape, float(ground_m)) if np.isscalar(ground_m)
         else np.asarray(ground_m, float).reshape(X.shape))
    m = np.ones(X.shape, bool) if mask is None else mask
    R = np.stack([X[m], Y[m], Z[m] + rx_height], -1)
    total, per_ev_ac = search_points(trajs, events, clip_start_utc, R, c, dts,
                                     cand=cand, max_pts=max_pts, log=log)
    bd = np.argmin(total, axis=0)
    ar = np.arange(R.shape[0])
    score = np.full(X.shape, np.inf)
    score[m] = total[bd, ar]
    best_dt = np.full(X.shape, np.nan)
    best_dt[m] = np.asarray(dts)[bd]
    best_ac = []
    for ac in per_ev_ac:
        full = np.full(X.shape, -1, dtype=int)
        full[m] = ac[bd, ar]
        best_ac.append(full)
    return SearchResult(xs=xs, ys=ys, score=score, best_dt=best_dt,
                        best_ac=best_ac, trajs=trajs)


def coarse_to_fine(trajs, events, clip_start_utc, xs, ys, ground_m, c, dts,
                   cand=None, fine_m=25.0, fine_dt=0.25, keep_rel=1.5, keep_abs=0.15,
                   max_fine_points=25000, max_fine_dts=41, ground_fn=None, log=print):
    """Coarse grid over the whole area, then a fine grid (fine_m) restricted
    to the neighbourhood of every coarse cell scoring within
    keep_rel * best + keep_abs, with finer clock steps around the offsets
    those cells preferred."""
    coarse = grid_search(trajs, events, clip_start_utc, xs, ys, ground_m, c, dts,
                         cand=cand, log=log)
    smin = np.min(coarse.score)
    if not np.isfinite(smin):
        return coarse, None
    keep = coarse.score <= keep_rel * smin + keep_abs
    cs = float(xs[1] - xs[0])
    Xc, Yc = np.meshgrid(xs, ys)
    kx, ky = Xc[keep], Yc[keep]
    step = fine_m
    while True:
        fxs = np.arange(kx.min() - cs, kx.max() + cs + step / 2, step)
        fys = np.arange(ky.min() - cs, ky.max() + cs + step / 2, step)
        FX, FY = np.meshgrid(fxs, fys)
        # fine cell kept if its coarse parent (or a neighbour) was kept
        ix = np.clip(np.round((FX - xs[0]) / cs).astype(int), 0, len(xs) - 1)
        iy = np.clip(np.round((FY - ys[0]) / cs).astype(int), 0, len(ys) - 1)
        kd = keep.copy()
        kd[1:, :] |= keep[:-1, :]; kd[:-1, :] |= keep[1:, :]
        kd[:, 1:] |= kd[:, :-1].copy(); kd[:, :-1] |= kd[:, 1:].copy()
        mask = kd[iy, ix]
        if mask.sum() <= max_fine_points:
            break
        step *= 1.4
    dk = coarse.best_dt[keep]
    dstep = float(np.median(np.diff(dts))) if len(dts) > 1 else 1.0
    lo, hi = dk.min() - dstep, dk.max() + dstep
    ddt = fine_dt
    while (hi - lo) / ddt + 1 > max_fine_dts:
        ddt *= 1.5
    fdts = np.arange(lo, hi + ddt / 2, ddt)
    g = ground_m if (np.isscalar(ground_m) or ground_fn is None) else ground_fn(FX, FY)
    log(f"  refine: {int(mask.sum())} cells at {step:.0f} m, {len(fdts)} clock offsets "
        f"({ddt:.2f} s steps)")
    fine = grid_search(trajs, events, clip_start_utc, fxs, fys, g, c, fdts,
                       cand=cand, mask=mask, log=lambda *a: None)
    return coarse, fine
