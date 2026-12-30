"""Diagnostic figures."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .physics import received_frequency

COLORS = ["lime", "cyan", "orange", "magenta", "yellow", "white"]


def _pool(sub, t, f, max_t=2400, max_f=900):
    """Max-pool a spectrogram slice for display (keeps thin lines visible)."""
    kt = int(np.ceil(sub.shape[1] / max_t))
    kf = int(np.ceil(sub.shape[0] / max_f))
    if kt > 1:
        n = sub.shape[1] // kt * kt
        sub = sub[:, :n].reshape(sub.shape[0], -1, kt).max(axis=2)
        t = t[:n].reshape(-1, kt).mean(axis=1)
    if kf > 1:
        n = sub.shape[0] // kf * kf
        sub = sub[:n].reshape(-1, kf, sub.shape[1]).max(axis=1)
        f = f[:n].reshape(-1, kf).mean(axis=1)
    return sub, t, f


def _show(ax, S, Z, tm, fm):
    sub, t, f = _pool(Z[np.ix_(fm, tm)], S.t[tm], S.f[fm])
    v = np.percentile(sub, [30, 99.7])
    ax.pcolormesh(t, f, sub, shading="auto", cmap="magma", vmin=max(0, v[0]), vmax=v[1])


def _title(fit):
    s = fit.sigma
    flag = "" if fit.ok else "   [UNRELIABLE]"
    return (f"v = {fit.speed_ms:.1f}±{s['speed_ms']:.1f} m/s ({fit.speed_ms*1.9438:.0f} kt)   "
            f"CPA slant = {fit.cpa_slant_m:.0f}±{s['cpa_slant_m']:.0f} m   "
            f"heard CPA = {fit.t_cpa_heard_s:.1f} s{flag}")


def diagnostic(S, track, fit, out_png: str, pad: float = 0.25):
    """Single-track fit (analyze.py)."""
    fig, (ax, axr) = plt.subplots(2, 1, figsize=(11, 7), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1]})
    lo, hi = track.band
    fm = (S.f >= lo * (1 - pad)) & (S.f <= hi * (1 + pad))
    span = track.t.max() - track.t.min()
    tm = (S.t >= track.t.min() - 0.1 * span) & (S.t <= track.t.max() + 0.1 * span)
    _show(ax, S, S.line, tm, fm)
    ax.plot(track.t, track.f, ".", ms=2, color="cyan", label="measured track")
    tt = np.linspace(track.t.min(), track.t.max(), 600)
    ax.plot(tt, received_frequency(tt, fit.f0_hz, fit.speed_ms, fit.cpa_slant_m,
                                   fit.t_cpa_emit_s, fit.c_ms),
            "-", lw=1.2, color="lime", label="Doppler fit")
    ax.axvline(fit.t_cpa_heard_s, color="w", ls="--", lw=0.8)
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(_title(fit), fontsize=10)
    ax.legend(loc="upper right")
    res = track.f - received_frequency(track.t, fit.f0_hz, fit.speed_ms,
                                       fit.cpa_slant_m, fit.t_cpa_emit_s, fit.c_ms)
    axr.plot(track.t, res, ".", ms=2)
    axr.axhline(0, color="k", lw=0.5)
    axr.set_ylabel("Residual (Hz)")
    axr.set_xlabel("Clip time (s)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def event_plot(S, ev, out_png: str, label: str = ""):
    """One detected event with all its harmonics, raw and annotated."""
    fit = ev.fit
    t0, t1 = ev.t_range_s
    span = t1 - t0
    tm = (S.t >= t0 - 0.25 * span) & (S.t <= t1 + 0.25 * span)
    flo, fhi = ev.f_range_hz
    fm = (S.f >= flo * 0.8) & (S.f <= fhi * 1.2)
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    _show(a1, S, S.line, tm, fm)
    _show(a2, S, S.line, tm, fm)
    for i, tr in enumerate(ev.tracks):
        a2.plot(tr.t, tr.f, ".", ms=1.5, color="cyan")
        if fit is not None:
            tt = np.linspace(tr.t.min() - 0.2 * span, tr.t.max() + 0.2 * span, 500)
            a2.plot(tt, received_frequency(tt, fit.f0_all_hz[i], fit.speed_ms,
                                           fit.cpa_slant_m, fit.t_cpa_emit_s, fit.c_ms),
                    "-", lw=1, color="lime")
    if fit is not None:
        a2.axvline(fit.t_cpa_heard_s, color="w", ls="--", lw=0.8)
        a1.set_title(f"{label}  {_title(fit)}", fontsize=10)
        if fit.warnings:
            a2.text(0.01, 0.02, "\n".join(fit.warnings), transform=a2.transAxes,
                    color="w", fontsize=8, va="bottom")
    else:
        a1.set_title(f"{label}  fit failed: {ev.error}")
    a1.set_ylabel("Hz (line view)")
    a2.set_ylabel("Hz (tracks + fit)")
    a2.set_xlabel("Clip time (s)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def tracks_overview(S, tracks, events, out_prefix: str, chunk_s: float = 600,
                    fmin=50, fmax=600, t_range=None, first_label: int = 1):
    """Long recording in chunks, all candidate tracks + numbered events."""
    paths = []
    fm = (S.f >= fmin) & (S.f <= fmax)
    in_event = {id(tr) for ev in events for tr in ev.tracks}
    t0, t1 = t_range if t_range else (S.t[0], S.t[-1])
    n = max(1, int(np.ceil((t1 - t0) / chunk_s)))
    for c in range(n):
        lo, hi = t0 + c * chunk_s, min(t1, t0 + (c + 1) * chunk_s)
        tm = (S.t >= lo) & (S.t <= hi)
        if tm.sum() < 2:
            continue
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(18, 9), sharex=True)
        _show(a1, S, S.line, tm, fm)
        _show(a2, S, S.line, tm, fm)
        for tr in tracks:
            if id(tr) not in in_event and tr.t[-1] >= lo and tr.t[0] <= hi:
                a2.plot(tr.t, tr.f, "-", lw=0.8, color="grey")
        for k, ev in enumerate(events):
            col = "lime" if ev.reliable else "orange"
            for tr in ev.tracks:
                if tr.t[-1] >= lo and tr.t[0] <= hi:
                    a2.plot(tr.t, tr.f, "-", lw=1.2, color=col)
            tc = ev.fit.t_cpa_heard_s if ev.fit else ev.t_range_s[0]
            if lo <= tc <= hi:
                a2.text(tc, fmax * 0.97, f"E{k+first_label}", color=col, ha="center",
                        va="top", fontsize=11, weight="bold")
        for ax in (a1, a2):
            ax.set_yscale("log")
            ticks = [t for t in (50, 75, 100, 150, 200, 300, 400, 600, 800) if fmin <= t <= fmax]
            ax.set_yticks(ticks)
            ax.set_yticklabels([str(t) for t in ticks])
            ax.set_ylabel("Hz")
        a1.set_title(f"{lo:.0f}-{hi:.0f} s   top: line view   bottom: green = reliable event, "
                     f"orange = event with failed checks, grey = other down-sweeping tracks")
        a2.set_xlabel("Clip time (s)")
        fig.tight_layout()
        p = f"{out_prefix}_{c:02d}.png" if n > 1 or t_range is None else f"{out_prefix}.png"
        fig.savefig(p, dpi=90)
        plt.close(fig)
        paths.append(p)
    return paths
