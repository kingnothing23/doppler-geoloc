"""Automatic detection of aircraft Doppler sweeps in long recordings.

Pipeline (all on the line-enhanced spectrogram, see spectro.py):
  1. peaks     local maxima across frequency above k * noise sigma
  2. link      greedy frame-to-frame linking with slope prediction and gaps
  3. merge     join pieces of the same faint line broken by short dropouts
  4. filter    keep long, well-filled tracks whose frequency goes DOWN
  5. group     harmonics of one aircraft: the ratio between two of its
               lines is constant over time (Doppler scales all of them by
               the same factor) -> constant-ratio tracks = one event
  6. fit       joint Doppler fit per event + quality checks
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import maximum_filter

from .fit import DopplerFit, fit_tracks
from .spectro import Spectrogram, Track, noise_sigma


@dataclass
class DetectParams:
    fmin: float = 50.0
    fmax: float = 1000.0
    k_sigma: float = 3.0          # peak threshold, in noise sigmas
    min_db: float = 3.0           # absolute floor for the threshold (dB)
    max_slew_hz_s: float = 12.0   # fastest plausible sweep rate
    gap_s: float = 4.0            # max dropout inside a track
    merge_gap_s: float = 20.0     # max dropout bridged when merging pieces
    min_dur_s: float = 20.0       # shortest track worth keeping
    min_fill: float = 0.35        # fraction of frames with a detection
    min_drop: float = 0.015       # min relative frequency drop start->end
    ratio_tol: float = 0.006      # harmonic grouping: rel. std of ratio
    nms_hz: float = 4.0           # keep only the strongest peak within +-nms_hz
    absorb_rel: float = 0.012     # absorb a track if the event curve fits it
    absorb_min_hz: float = 1.5    #   to within max(absorb_min_hz, absorb_rel*f)
    dup_rel: float = 0.01         # same line twice if f0 within this fraction
    res_hz: float = 0.0           # STFT resolution, set from the spectrogram


@dataclass
class Event:
    tracks: list
    fit: DopplerFit | None
    snr_db: float
    duration_s: float
    f_range_hz: tuple
    t_range_s: tuple
    error: str | None = None
    harmonics: list = field(default_factory=list)   # f0 of each line
    refined: bool = False                            # re-measured on sharp STFT

    @property
    def reliable(self):
        return self.fit is not None and self.fit.ok


def find_peaks(S: Spectrogram, p: DetectParams):
    fm = (S.f >= p.fmin) & (S.f <= p.fmax)
    L = S.line[fm]
    f = S.f[fm]
    thr = max(p.min_db, p.k_sigma * noise_sigma(S, p.fmin, p.fmax))
    k = max(3, int(round(2 * p.nms_hz / S.df)) | 1)
    Lmax = maximum_filter(L, size=(k, 1), mode="nearest")
    c = L[1:-1]
    mask = (c > L[:-2]) & (c >= L[2:]) & (c > thr) & (c >= Lmax[1:-1])
    bi, tj = np.nonzero(mask)
    bi = bi + 1
    y0, y1, y2 = L[bi - 1, tj], L[bi, tj], L[bi + 1, tj]
    den = y0 - 2 * y1 + y2
    off = np.where(den != 0, 0.5 * (y0 - y2) / np.where(den == 0, 1, den), 0)
    off = np.clip(off, -0.5, 0.5)
    freq = f[bi] + off * S.df
    order = np.lexsort((-y1, tj))         # by frame, strongest first
    return tj[order], freq[order], y1[order], thr


def link_peaks(S: Spectrogram, frames, freqs, vals, p: DetectParams):
    dt, df = S.dt, S.df
    gap_fr = max(1, int(round(p.gap_s / dt)))
    active, done = [], []
    starts = np.searchsorted(frames, np.arange(len(S.t) + 1))
    for j in range(len(S.t)):
        a, b = starts[j], starts[j + 1]
        still = []
        for tr in active:
            (still if j - tr["j"][-1] <= gap_fr else done).append(tr)
        active = still
        if a == b:
            continue
        # predicted frequency for each active track
        pred, tol = [], []
        for tr in active:
            n = len(tr["j"])
            if n >= 6:
                k = min(n, 20)
                tt = np.array(tr["j"][-k:]) * dt
                slope = np.polyfit(tt, tr["f"][-k:], 1)[0]
            else:
                slope = 0.0
            g = j - tr["j"][-1]
            pred.append(tr["f"][-1] + slope * g * dt)
            tol.append(1.5 * df + 0.5 * p.max_slew_hz_s * g * dt)
        pred = np.array(pred)
        tol = np.array(tol)
        taken = np.zeros(len(active), dtype=bool)
        for q in range(a, b):
            fq = freqs[q]
            if len(active):
                dist = np.abs(pred - fq)
                dist[taken] = np.inf
                i = int(np.argmin(dist))
                if dist[i] <= tol[i]:
                    tr = active[i]
                    tr["j"].append(j); tr["f"].append(fq); tr["v"].append(vals[q])
                    taken[i] = True
                    continue
            active.append({"j": [j], "f": [fq], "v": [vals[q]]})
            pred = np.append(pred, fq)
            tol = np.append(tol, 1.5 * df)
            taken = np.append(taken, True)
    done.extend(active)
    min_n = max(5, int(0.25 * p.min_dur_s / dt))
    return [tr for tr in done if len(tr["j"]) >= min_n]


def _endpoint(tr, end: bool, dt, k=15):
    j = np.array(tr["j"][-k:] if end else tr["j"][:k]) * dt
    f = np.array(tr["f"][-k:] if end else tr["f"][:k])
    slope = np.polyfit(j, f, 1)[0] if len(j) >= 4 else 0.0
    return (j[-1] if end else j[0]), (f[-1] if end else f[0]), slope


def merge_pieces(pieces, S: Spectrogram, p: DetectParams):
    """Chain pieces of the same line separated by dropouts (single pass).

    For each piece, the best successor is a piece that starts within
    merge_gap_s after it ends, where the extrapolated frequencies meet.
    Each piece has at most one successor and one predecessor.
    """
    import bisect
    dt, df = S.dt, S.df
    n = len(pieces)
    if n < 2:
        return pieces
    ends = [_endpoint(tr, True, dt) for tr in pieces]
    starts = [_endpoint(tr, False, dt) for tr in pieces]
    order = sorted(range(n), key=lambda i: starts[i][0])
    st_times = [starts[i][0] for i in order]
    cand = []
    for a in range(n):
        ta, fa, sa = ends[a]
        lo = bisect.bisect_right(st_times, ta)
        hi = bisect.bisect_right(st_times, ta + p.merge_gap_s)
        for idx in range(lo, hi):
            b = order[idx]
            if b == a:
                continue
            tb, fb, sb = starts[b]
            gap = tb - ta
            d = abs(fa + 0.5 * (sa + sb) * gap - fb)
            # the jump must be explained by the slopes at both ends: a flat
            # piece, a gap, then another flat piece at a different frequency
            # is two unrelated tones, not one sweep
            if d <= 2 * df + 0.3 * max(abs(sa), abs(sb)) * gap:
                cand.append((d, a, b))
    cand.sort()
    succ, has_pred = {}, set()
    for d, a, b in cand:
        if a in succ or b in has_pred:
            continue
        # avoid cycles
        x = b
        while x in succ:
            x = succ[x]
        if x == a:
            continue
        succ[a] = b
        has_pred.add(b)
    out = []
    for a in range(n):
        if a in has_pred:
            continue
        chain = {"j": [], "f": [], "v": []}
        x = a
        while True:
            for key in ("j", "f", "v"):
                chain[key] = chain[key] + pieces[x][key]
            if x not in succ:
                break
            x = succ[x]
        out.append(chain)
    return out


def to_tracks(pieces, S: Spectrogram, p: DetectParams):
    dt = S.dt
    out = []
    for tr in pieces:
        j = np.array(tr["j"])
        span = (j[-1] - j[0]) * dt
        if span < p.min_dur_s:
            continue
        fill = len(j) / max(1, j[-1] - j[0] + 1)
        if fill < p.min_fill:
            continue
        f = np.array(tr["f"])
        k = max(3, len(f) // 7)
        drop = (np.median(f[:k]) - np.median(f[-k:])) / np.median(f)
        if drop < p.min_drop:
            continue
        out.append(Track(t=S.t[j], f=f, snr_db=np.array(tr["v"]),
                         band=(float(f.min()), float(f.max()))))
    return out


def _same_source(a: Track, b: Track, tol: float) -> bool:
    lo, hi = max(a.t[0], b.t[0]), min(a.t[-1], b.t[-1])
    if hi - lo < 0.5 * min(a.duration, b.duration) or hi - lo < 10:
        return False
    tt = np.linspace(lo, hi, 60)
    ra = np.interp(tt, a.t, a.f) / np.interp(tt, b.t, b.f)
    return float(np.std(ra) / np.mean(ra)) < tol


def group_harmonics(tracks, p: DetectParams):
    n = len(tracks)
    parent = list(range(n))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for k in range(i + 1, n):
            if _same_source(tracks[i], tracks[k], p.ratio_tol):
                parent[root(i)] = root(k)
    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(tracks[i])
    return list(groups.values())


def _curve_match(fit: DopplerFit, tr: Track, p: DetectParams):
    """Best f0 for `tr` with v, d, t_cpa fixed to `fit`; returns (f0, ok)."""
    from .physics import received_frequency
    m = received_frequency(tr.t, 1.0, fit.speed_ms, fit.cpa_slant_m,
                           fit.t_cpa_emit_s, fit.c_ms)
    f0 = float(np.median(tr.f / m))
    res = tr.f - f0 * m
    rr = 1.4826 * np.median(np.abs(res - np.median(res)))
    return f0, rr <= max(p.absorb_min_hz, p.absorb_rel * np.median(tr.f))


def _overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


def _absorb(groups, fits, c, p: DetectParams):
    """Strongest plausible event first: pull in every other track its
    curve explains (harmonics, duplicate ridges, fragments), then refit."""
    def strength(i):
        f = fits[i]
        plaus = f is not None and f.sigma["speed_ms"] < 0.3 * f.speed_ms
        return (plaus, f is not None and f.ok,
                sum(np.sum(tr.snr_db) for tr in groups[i]))
    order = sorted(range(len(groups)), key=strength, reverse=True)
    alive = {i: list(groups[i]) for i in order}
    for i in order:
        if i not in alive or fits[i] is None:
            continue
        fi = fits[i]
        if not fi.sigma["speed_ms"] < 0.3 * fi.speed_ms:
            continue
        g0 = min(tr.t[0] for tr in alive[i])
        g1 = max(tr.t[-1] for tr in alive[i])
        f0s = [_curve_match(fi, tr, p)[0] for tr in alive[i]]
        changed = False
        for k in order:
            if k == i or k not in alive:
                continue
            members = alive[k]
            h0 = min(tr.t[0] for tr in members)
            h1 = max(tr.t[-1] for tr in members)
            if _overlap(g0, g1, h0, h1) < 0.3 * (h1 - h0):
                continue
            matches = [_curve_match(fi, tr, p) for tr in members]
            if not all(ok for _, ok in matches):
                continue
            for tr, (f0, _) in zip(members, matches):
                if all(abs(f0 - e) > p.dup_rel * e for e in f0s):
                    alive[i].append(tr)
                    f0s.append(f0)
            del alive[k]
            changed = True
        if changed:
            alive[i].sort(key=lambda tr: -np.sum(tr.snr_db))
            try:
                fits[i] = fit_tracks(alive[i], c, res_hz=p.res_hz)
            except Exception:  # noqa: BLE001
                pass
    return [(alive[i], fits[i]) for i in order if i in alive]


def _concat_same_line(tracks, fit, p: DetectParams):
    """Pieces of one line (same f0, little time overlap) -> one track."""
    f0s = list(fit.f0_all_hz)
    used = [False] * len(tracks)
    out = []
    for i in range(len(tracks)):
        if used[i]:
            continue
        parts = [tracks[i]]
        used[i] = True
        for k in range(i + 1, len(tracks)):
            if used[k] or abs(f0s[k] - f0s[i]) > p.dup_rel * f0s[i]:
                continue
            ov = _overlap(tracks[i].t[0], tracks[i].t[-1], tracks[k].t[0], tracks[k].t[-1])
            if ov < 0.2 * min(tracks[i].duration, tracks[k].duration):
                parts.append(tracks[k])
                used[k] = True
        if len(parts) == 1:
            out.append(parts[0])
            continue
        t = np.concatenate([q.t for q in parts])
        o = np.argsort(t)
        out.append(Track(t=t[o], f=np.concatenate([q.f for q in parts])[o],
                         snr_db=np.concatenate([q.snr_db for q in parts])[o],
                         band=(min(q.band[0] for q in parts), max(q.band[1] for q in parts))))
    return out


def _better(new: DopplerFit, old: DopplerFit | None) -> bool:
    if old is None:
        return True
    if len(new.warnings) != len(old.warnings):
        return len(new.warnings) < len(old.warnings)
    return new.sigma["speed_ms"] / new.speed_ms < old.sigma["speed_ms"] / old.speed_ms


def _span(g):
    return min(q.t[0] for q in g), max(q.t[-1] for q in g)


def _frange(g):
    return min(q.f.min() for q in g), max(q.f.max() for q in g)


def _sequential_union(gi, gk, p: DetectParams):
    """Two events that follow each other in time can only be ONE line that
    was interrupted: same rest frequency, continuous in frequency. Join the
    strongest track of each into a single track (one f0), or return None."""
    a = max(gi, key=lambda q: np.sum(q.snr_db))
    b = max(gk, key=lambda q: np.sum(q.snr_db))
    if a.t[0] > b.t[0]:
        a, b = b, a
    # the later piece must start where the earlier one was heading
    k = max(3, len(a.t) // 8)
    fa_end = float(np.median(a.f[-k:]))
    fb_start = float(np.median(b.f[:max(3, len(b.t) // 8)]))
    if not (fb_start <= fa_end * 1.02 and fb_start >= fa_end * 0.70):
        return None
    t = np.concatenate([a.t, b.t])
    o = np.argsort(t)
    return [Track(t=t[o], f=np.concatenate([a.f, b.f])[o],
                  snr_db=np.concatenate([a.snr_db, b.snr_db])[o],
                  band=(min(a.band[0], b.band[0]), max(a.band[1], b.band[1])))]


def _merge_joint(items, c, p: DetectParams, max_gap_s: float = 90.0):
    """Join events that are better explained as ONE aircraft. Two cases:
      - overlapping in time: lines present together = harmonics (each its
        own f0); late-starting harmonic, duplicate ridge
      - one after the other: only as a single interrupted line (one f0,
        frequency continuity). Separate f0s for pieces at different times
        would let the fit glue almost anything together.
    Accept only if the joint fit follows every track and is at least as
    clean as each part. Pair fits are cached between rounds."""
    items = list(items)
    cache = {}

    def joint(gi, gk):
        key = (id(gi), id(gk))
        if key in cache:
            return cache[key]
        res = None
        a0, a1 = _span(gi)
        b0, b1 = _span(gk)
        ov = min(a1, b1) - max(a0, b0)
        try:
            if ov >= 0.3 * min(a1 - a0, b1 - b0):          # simultaneous
                fj = fit_tracks(gi + gk, c, res_hz=p.res_hz)
                merged = _concat_same_line(gi + gk, fj, p)
                if len(merged) < len(gi) + len(gk):
                    fj = fit_tracks(merged, c, res_hz=p.res_hz)
                res = (merged, fj)
            elif -max_gap_s <= ov:                            # sequential
                merged = _sequential_union(gi, gk, p)       # checks continuity
                if merged is not None:
                    res = (merged, fit_tracks(merged, c, res_hz=p.res_hz))
        except Exception:  # noqa: BLE001
            res = None
        cache[key] = res
        return res

    while True:
        best = None
        for i in range(len(items)):
            for k in range(i + 1, len(items)):
                gi, fi = items[i]
                gk, fk = items[k]
                a0, a1 = _span(gi)
                b0, b1 = _span(gk)
                if max(a0, b0) - min(a1, b1) > max_gap_s:
                    continue
                r = joint(gi, gk)
                if r is None:
                    continue
                merged, fj = r
                tol = max(p.absorb_min_hz, p.absorb_rel * fj.f0_hz)
                if fj.robust_rms_hz > tol:
                    continue
                if not (fj.sigma["speed_ms"] < 0.3 * fj.speed_ms):
                    continue
                if _better(fj, fi) and _better(fj, fk) or (fj.ok and not (fi and fi.ok and fk and fk.ok)):
                    score = (len(fj.warnings), fj.sigma["speed_ms"] / fj.speed_ms)
                    if best is None or score < best[0]:
                        best = (score, i, k, merged, fj)
        if best is None:
            return items
        _, i, k, merged, fj = best
        items = [it for n, it in enumerate(items) if n not in (i, k)] + [(merged, fj)]


def detect_events(S: Spectrogram, c: float, p: DetectParams | None = None,
                  log=print):
    p = p or DetectParams()
    p.res_hz = 1.0 / getattr(S, "win_s", 1.0)
    frames, freqs, vals, thr = find_peaks(S, p)
    log(f"  peaks: {len(frames)} above {thr:.1f} dB")
    pieces = link_peaks(S, frames, freqs, vals, p)
    pieces = merge_pieces(pieces, S, p)
    tracks = to_tracks(pieces, S, p)
    log(f"  tracks: {len(pieces)} linked, {len(tracks)} long down-sweeps")
    groups = [sorted(g, key=lambda tr: -np.sum(tr.snr_db))
              for g in group_harmonics(tracks, p)]
    fits = []
    for g in groups:
        try:
            fits.append(fit_tracks(g, c, res_hz=p.res_hz))
        except Exception:  # noqa: BLE001
            fits.append(None)
    events = []
    for grp, fit in _merge_joint(_absorb(groups, fits, c, p), c, p):
        t_lo = min(tr.t[0] for tr in grp)
        t_hi = max(tr.t[-1] for tr in grp)
        f_lo = min(tr.f.min() for tr in grp)
        f_hi = max(tr.f.max() for tr in grp)
        ev = Event(tracks=grp, fit=None,
                   snr_db=float(np.median(np.concatenate([tr.snr_db for tr in grp]))),
                   duration_s=float(t_hi - t_lo), f_range_hz=(f_lo, f_hi),
                   t_range_s=(t_lo, t_hi))
        ev.fit = fit
        if fit is None:
            ev.error = "Doppler fit failed"
        else:
            ev.harmonics = fit.f0_all_hz
        events.append(ev)
    events.sort(key=lambda e: e.fit.t_cpa_heard_s if e.fit else e.t_range_s[0])
    return events, tracks


def refine_event(x, fs, ev: Event, c: float, t_offset: float = 0.0,
                 win_s: float = 1.0, hop_s: float = 0.25, smooth_s: float = 1.0,
                 corridor=(0.03, 0.012), k_sigma: float = 2.5,
                 harmonics: bool = True, max_harmonic: int = 8,
                 max_extra_lines: int = 8) -> Event:
    """Second pass: re-measure an event on a sharper spectrogram.

    Detection runs on a heavily averaged spectrogram (faint lines show up)
    which smears the fast middle of a sweep. Here each harmonic is re-traced
    on a sharper STFT, searching only a narrow corridor around the current
    fit (+-3 %, then +-1.2 %), so the noisier view stays usable. Kept only if
    the refined fit is at least as clean as the original.
    """
    from .physics import received_frequency
    from .spectro import compute
    fit = ev.fit
    if fit is None or not (fit.sigma["speed_ms"] < 0.5 * fit.speed_ms):
        return ev
    tau = fit.cpa_slant_m / max(fit.speed_ms, 1.0)
    t0 = max(0.0, min(ev.t_range_s[0], fit.t_cpa_heard_s - 4 * tau) - 5) - t_offset
    t1 = min(len(x) / fs, max(ev.t_range_s[1], fit.t_cpa_heard_s + 4 * tau) + 5 - t_offset)
    a, b = int(t0 * fs), int(t1 * fs)
    if b - a < int(10 * win_s * fs) or not np.isfinite(t0) or not np.isfinite(t1):
        return ev
    shift = c / (c - min(fit.speed_ms, 0.8 * c))
    fmax = max(fit.f0_all_hz) * shift * 1.1
    if harmonics:   # room for harmonic search above the known lines
        fmax = max(fmax, min(fit.f0_all_hz) * max_harmonic * shift * 1.05)
    try:
        S = compute(x[a:b], fs, win_s=win_s, hop_s=hop_s, fmin=20.0,
                    fmax=min(fmax, fs / 2 * 0.95), smooth_s=smooth_s, bg_s=60.0)
        if S.line.ndim != 2 or S.line.shape[0] < 8 or S.line.shape[1] < 20:
            return ev
    except Exception:  # noqa: BLE001  (degenerate segment: keep first-pass fit)
        return ev
    S.t = S.t + t0 + t_offset
    sig = noise_sigma(S, 20.0)
    best_fit, best_tracks = fit, ev.tracks
    cur = fit
    t_lo, t_hi = cur.t_cpa_heard_s - 3 * tau, cur.t_cpa_heard_s + 3 * tau

    def trace(f0, cr, scale=1.0):
        pred = scale * received_frequency(S.t, f0, cur.speed_ms, cur.cpa_slant_m,
                                          cur.t_cpa_emit_s, c)
        ts, fs_, vs, n_try = [], [], [], 0
        for j, fp in enumerate(pred):
            if not (t_lo <= S.t[j] <= t_hi):
                continue
            lo, hi = np.searchsorted(S.f, [fp * (1 - cr), fp * (1 + cr)])
            if hi - lo < 3:
                continue
            n_try += 1
            col = S.line[lo:hi, j]
            k = int(np.argmax(col))
            if col[k] < k_sigma * sig or k in (0, hi - lo - 1):
                continue
            y0, y1, y2 = col[k - 1], col[k], col[k + 1]
            den = y0 - 2 * y1 + y2
            off = np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5) if den != 0 else 0.0
            ts.append(S.t[j]); fs_.append(S.f[lo + k] + off * S.df); vs.append(col[k])
        return ts, fs_, vs, (len(ts) / n_try if n_try else 0.0)

    for cr in corridor:
        tracks = []
        for f0 in cur.f0_all_hz:
            ts, fs_, vs, rate = trace(f0, cr)
            # off-source control: same search on parallel curves +-8 % away,
            # where there is no line. A corridor search always finds *some*
            # noise peaks that agree with the curve; keep a harmonic only if
            # it clearly beats the control.
            null = 0.5 * (trace(f0, cr, 0.92)[3] + trace(f0, cr, 1.08)[3])
            if len(ts) < 20 or rate < 0.35 or rate < 2.5 * null:
                continue
            tracks.append(Track(t=np.array(ts), f=np.array(fs_), snr_db=np.array(vs),
                                band=(min(fs_), max(fs_))))
        if not tracks:
            break
        try:
            new = fit_tracks(tracks, c, res_hz=1.0 / win_s)
        except Exception:  # noqa: BLE001
            break
        cur = new
        if _better(new, best_fit) or (len(new.warnings) <= len(best_fit.warnings)
                                      and new.n_points > 1.3 * best_fit.n_points):
            best_fit, best_tracks = new, tracks
    # Harmonic search: aircraft often show a whole comb of lines (engine and
    # propeller orders) of which detection only linked one or two. Every line
    # of one aircraft follows the same curve scaled by its own f0, so test
    # simple ratios of the strongest line's f0 and keep those that beat the
    # off-source control (here +-4 %, which falls between the lines of a comb
    # of up to ~12 orders).
    if harmonics and best_fit is not None and best_fit.sigma["speed_ms"] < 0.3 * best_fit.speed_ms:
        cur = best_fit
        base = best_fit.f0_hz
        have = list(best_fit.f0_all_hz)
        f_top = S.f[-1] / shift
        ratios = sorted({k / m for m in (1, 2, 3, 4) for k in range(1, 4 * max_harmonic + 1)
                         if 0.24 <= k / m <= max_harmonic})
        extra = []
        for r in ratios:
            f0c = base * r
            if f0c < 25 or f0c > f_top or any(abs(f0c - h) < 0.03 * h for h in have):
                continue
            ts, fs_, vs, rate = trace(f0c, corridor[-1])
            null = 0.5 * (trace(f0c, corridor[-1], 0.96)[3] + trace(f0c, corridor[-1], 1.04)[3])
            if len(ts) < 20 or rate < 0.35 or rate < 2.5 * null:
                continue
            extra.append((rate / max(null, 0.02), Track(t=np.array(ts), f=np.array(fs_),
                                                        snr_db=np.array(vs), band=(min(fs_), max(fs_)))))
            have.append(f0c)
        if extra:
            extra.sort(key=lambda e: -e[0])
            trial = list(best_tracks) + [tr for _, tr in extra[:max_extra_lines]]
            try:
                new = fit_tracks(trial, c, res_hz=1.0 / win_s)
                if len(new.warnings) <= len(best_fit.warnings) and \
                        new.sigma["speed_ms"] <= 1.1 * best_fit.sigma["speed_ms"]:
                    best_fit, best_tracks = new, trial
            except Exception:  # noqa: BLE001
                pass
    if best_fit is not fit:
        ev.fit, ev.tracks, ev.harmonics = best_fit, best_tracks, best_fit.f0_all_hz
        ev.refined = True
    return ev
