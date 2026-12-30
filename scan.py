#!/usr/bin/env python3
"""Find every aircraft Doppler sweep in a recording, automatically.

    python scan.py recording.mp4 --temp 9 --out results
    python scan.py recording.mp4 --start-clock 05:46 --temp 12
    python scan.py recording.mp4 --mode far      # only the distant-jet preset
    python scan.py recording.mp4 --mode close    # only the close-pass preset

By default (--mode auto) two presets run one after the other and their
results are merged:
  far    faint, slow sweeps of distant aircraft (km away): 2 s window,
         4 s power averaging, 50-600 Hz, tracks >= 20 s
  close  loud, fast sweeps of nearby aircraft: 1 s window, no averaging,
         60-3000 Hz, tracks >= 5 s
Each event is then labelled
  reliable  the straight-line Doppler fit passes every check: speed and
            CPA distance can be trusted on their own
  usable    a real-looking down-sweep that failed a fit check (the aircraft
            turned, accelerated, or only part of the pass was heard). The
            location search (locate.py) can still use it, because it
            compares against the aircraft's REAL trajectory, not a
            straight line
  rejected  everything else (too short, slow and close = street traffic, ...)

Writes to <out>/<name>_scan/:
    events.csv / events.json   one row per event: status, preset, speed, CPA
                               distance, heard CPA time, harmonics, warnings,
                               and the measured track points (for locate.py)
    E01.png, E02.png ...       zoom on each event with tracks and fit
    overview_<preset>_b00_00.png ...  whole recording, all tracks
"""
import argparse
import csv
import json
import os
import time

import numpy as np

from doppler_geo import audio, spectro
from doppler_geo.detect import DetectParams, detect_events, refine_event
from doppler_geo.fit import aircraft_like
from doppler_geo.physics import speed_of_sound
from doppler_geo.plot import event_plot, tracks_overview

PRESETS = {
    "far": dict(win=2.0, hop=0.5, smooth=4.0, fmin=50.0, fmax=600.0, min_dur=20.0,
                max_slew=12.0, gap=4.0, block=1800.0, overlap=300.0),
    "close": dict(win=1.0, hop=0.1, smooth=0.0, fmin=60.0, fmax=3000.0, min_dur=5.0,
                  max_slew=40.0, gap=2.0, block=900.0, overlap=90.0),
}


def parse_clock(txt: str) -> float:
    parts = [float(v) for v in txt.split(":")]
    while len(parts) < 3:
        parts.append(0.0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def fmt_clock(sec: float) -> str:
    sec = sec % 86400
    return f"{int(sec // 3600):02d}:{int(sec % 3600 // 60):02d}:{int(sec % 60):02d}"


def _tau(f):
    return f.cpa_slant_m / max(f.speed_ms, 1.0)


def classify(ev):
    """reliable / usable / rejected (see module doc)."""
    f = ev.fit
    if f is None:
        return "rejected"
    if ev.reliable:
        return "reliable"
    if any("too fast" in w or "stuck at a fit limit" in w for w in f.warnings):
        return "rejected"
    ts = np.unique(np.round(np.concatenate([tr.t for tr in ev.tracks]), 2))
    if len(ts) < 30 or ts[-1] - ts[0] < 8.0:
        return "rejected"
    main = max(ev.tracks, key=lambda tr: len(tr.t))
    k = max(3, len(main.f) // 8)
    drop = (np.median(main.f[:k]) - np.median(main.f[-k:])) / np.median(main.f)
    if drop < 0.02:
        return "rejected"
    # confidently slow -> street traffic, can't be in ADS-B
    if f.speed_ms < 20 and f.sigma["speed_ms"] < 0.3 * f.speed_ms:
        return "rejected"
    return "usable"


def _rank(ev):
    st = {"reliable": 0, "usable": 1, "rejected": 2}[ev.status]
    f = ev.fit
    rel = f.sigma["speed_ms"] / max(f.speed_ms, 1.0) if f else 9.0
    return (st, len(f.warnings) if f else 99, rel)


def _same_event(a, b):
    """Two detections (from different presets) of the same pass?"""
    ov = min(a.t_range_s[1], b.t_range_s[1]) - max(a.t_range_s[0], b.t_range_s[0])
    short = min(a.t_range_s[1] - a.t_range_s[0], b.t_range_s[1] - b.t_range_s[0])
    if ov < 0.5 * max(short, 1.0):
        return False
    if a.fit is not None and b.fit is not None:
        tol = max(3.0, 0.5 * min(_tau(a.fit), _tau(b.fit)))
        return abs(a.fit.t_cpa_heard_s - b.fit.t_cpa_heard_s) <= tol
    return True


def run_preset(a, name, P, c, out, t_begin, t_end, log=print):
    win, hop, smooth = P["win"], P["hop"], P["smooth"]
    p = DetectParams(fmin=P["fmin"], fmax=P["fmax"], k_sigma=a.k_sigma,
                     min_dur_s=P["min_dur"], max_slew_hz_s=P["max_slew"], gap_s=P["gap"])
    fs = int(max(2000, 2 ** np.ceil(np.log2(2.2 * P["fmax"]))))
    blk, ov = P["block"], P["overlap"]
    starts = [t_begin]
    while starts[-1] + blk < t_end:
        starts.append(starts[-1] + blk - ov)
    log(f"[{name}] win {win}s, hop {hop}s, smooth {smooth}s, {P['fmin']:g}-{P['fmax']:g} Hz, "
        f"{len(starts)} block(s)")
    events = []
    for bi, b0 in enumerate(starts):
        b1 = min(t_end, b0 + blk)
        # an event belongs to the block whose core contains its heard CPA
        core0 = t_begin if bi == 0 else b0 + ov / 2
        core1 = t_end if bi == len(starts) - 1 else b1 - ov / 2
        if len(starts) > 1:
            log(f"  block {bi+1}/{len(starts)}: {b0:.0f}-{b1:.0f} s")
        x, fs_b = audio.load_audio(a.input, fs=fs, t0=b0, t1=b1)
        S = spectro.compute(x, fs_b, win_s=win, hop_s=hop, fmin=P["fmin"] * 0.8,
                            fmax=P["fmax"] * 1.05, smooth_s=smooth)
        S.t = S.t + b0
        evs, tracks = detect_events(S, c, p, log=lambda *_: None)
        if not a.no_refine:
            out_evs = []
            for ev in evs:
                try:
                    out_evs.append(refine_event(x, fs_b, ev, c, t_offset=b0))
                except Exception as e:  # noqa: BLE001
                    log(f"  (second pass skipped for one candidate: {e})")
                    out_evs.append(ev)
            evs = out_evs
        del x
        keep = []
        for ev in evs:
            tc = ev.fit.t_cpa_heard_s if ev.fit else 0.5 * sum(ev.t_range_s)
            if core0 <= tc < core1:
                keep.append(ev)
        for ev in keep:
            f = ev.fit
            if f is not None and _tau(f) < 1.5 * win:
                f.warnings.append(f"sweep too fast for the {win:g} s analysis window "
                                  f"(d/v = {_tau(f):.1f} s)")
            ev.preset = name
            ev.status = classify(ev)
            ev.plot_tmp = os.path.join(out, f"_tmp_{name}_{len(events):03d}.png")
            if ev.status != "rejected" or a.plot_rejected:
                event_plot(S, ev, ev.plot_tmp, label=name)
            events.append(ev)
        if not a.no_overview:
            tracks_overview(S, tracks, [e for e in keep if e.status != "rejected"],
                            os.path.join(out, f"overview_{name}_b{bi:02d}"),
                            chunk_s=a.chunk, fmin=P["fmin"], fmax=min(P["fmax"], 1500),
                            t_range=(core0, core1), first_label=1)
        del S
    return events


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--mode", choices=["auto", "far", "close"], default="auto")
    ap.add_argument("--close", action="store_true", help="same as --mode close")
    ap.add_argument("--temp", type=float, default=15.0, help="air temperature (C)")
    ap.add_argument("--t0", type=float, help="only scan from this clip time (s)")
    ap.add_argument("--t1", type=float, help="only scan up to this clip time (s)")
    ap.add_argument("--k-sigma", type=float, default=3.0, help="peak threshold (noise sigmas)")
    for key in ("win", "hop", "smooth", "fmin", "fmax", "min_dur", "block", "overlap"):
        ap.add_argument("--" + key.replace("_", "-"), type=float,
                        help=f"override the preset's {key}")
    ap.add_argument("--no-refine", action="store_true",
                    help="skip the second, sharper measurement pass")
    ap.add_argument("--no-overview", action="store_true", help="skip overview images")
    ap.add_argument("--plot-rejected", action="store_true", help="also plot rejected events")
    ap.add_argument("--chunk", type=float, default=600, help="overview seconds per image")
    ap.add_argument("--start-clock", help="wall-clock time at clip time 0, e.g. 05:46:00 "
                    "-> adds the real time of each CPA (for checking a flight tracker)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    mode = "close" if a.close else a.mode
    names = ["far", "close"] if mode == "auto" else [mode]

    name = os.path.splitext(os.path.basename(a.input))[0]
    out = os.path.join(a.out, f"{name}_scan")
    os.makedirs(out, exist_ok=True)
    for old in os.listdir(out):            # drop images from a previous run
        if old.endswith(".png") and (old[:1] in "E_" or old.startswith("overview")):
            os.remove(os.path.join(out, old))
    tic = time.time()
    c = speed_of_sound(a.temp)
    total = audio.duration(a.input)
    t_begin = a.t0 or 0.0
    t_end = min(a.t1, total) if a.t1 else total
    print(f"{a.input}: {(t_end - t_begin)/60:.1f} min, mode {mode}")

    all_ev = []
    for n in names:
        P = dict(PRESETS[n])
        for key in P:
            v = getattr(a, key, None)
            if v is not None:
                P[key] = v
        all_ev += run_preset(a, n, P, c, out, t_begin, t_end)

    # merge detections of the same pass found by both presets: keep the best
    all_ev.sort(key=_rank)
    events = []
    for ev in all_ev:
        dup = next((e for e in events if _same_event(e, ev)), None)
        if dup is None:
            events.append(ev)
        else:
            dup.also_found_by = getattr(dup, "also_found_by", []) + [ev.preset]
    events.sort(key=lambda e: e.fit.t_cpa_heard_s if e.fit else e.t_range_s[0])
    for k, ev in enumerate(events, 1):
        ev.name = f"E{k:02d}"
        if os.path.exists(ev.plot_tmp):
            os.replace(ev.plot_tmp, os.path.join(out, f"{ev.name}.png"))
    for f in os.listdir(out):
        if f.startswith("_tmp_"):
            os.remove(os.path.join(out, f))

    clock0 = parse_clock(a.start_clock) if a.start_clock else None
    rows = []
    for ev in events:
        f = ev.fit
        row = {"event": ev.name, "status": ev.status, "reliable": ev.reliable,
               "preset": ev.preset, "also_found_by": getattr(ev, "also_found_by", []),
               "refined": ev.refined,
               "t_start_s": round(ev.t_range_s[0], 1), "t_end_s": round(ev.t_range_s[1], 1),
               "n_lines": len(ev.tracks), "snr_db": round(ev.snr_db, 1)}
        if f is not None:
            r = f.ranges()
            row.update({
                "kind": "aircraft-like" if aircraft_like(f) else "ground-like (slow/close)",
                "t_cpa_heard_s": round(f.t_cpa_heard_s, 2),
                "speed_ms": round(f.speed_ms, 1), "speed_sigma": round(f.sigma["speed_ms"], 1),
                "cpa_slant_m": round(f.cpa_slant_m), "cpa_sigma": round(f.sigma["cpa_slant_m"]),
                "speed_range_ms": [round(v, 1) for v in r["speed_ms"]],
                "cpa_range_m": [round(v) for v in r["cpa_slant_m"]],
                "rms_hz": round(f.rms_hz, 2),
                "harmonics_hz": [round(h, 2) for h in f.f0_all_hz],
                "warnings": f.warnings,
                # raw measurements, used by the location search (locate.py)
                "tracks": [{"t": [round(float(v), 2) for v in tr.t],
                            "f": [round(float(v), 3) for v in tr.f],
                            "snr_db": [round(float(v), 1) for v in tr.snr_db]}
                           for tr in ev.tracks]})
        else:
            row["warnings"] = [f"fit failed: {ev.error}"]
        if clock0 is not None and "t_cpa_heard_s" in row:
            row["cpa_clock"] = fmt_clock(clock0 + row["t_cpa_heard_s"])
        rows.append(row)

    with open(os.path.join(out, "events.json"), "w") as fh:
        json.dump({"input": a.input, "temp_c": a.temp, "c_ms": c, "mode": mode,
                   "start_clock": a.start_clock, "events": rows}, fh, indent=2)
    cols = ["event", "status", "kind", "preset", "t_cpa_heard_s", "cpa_clock", "speed_ms",
            "speed_sigma", "cpa_slant_m", "cpa_sigma", "n_lines", "snr_db", "rms_hz",
            "t_start_s", "t_end_s", "warnings"]
    with open(os.path.join(out, "events.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({**r, "warnings": "; ".join(r.get("warnings", []))})

    shown = [r for r in rows if r["status"] != "rejected"]
    n_rej = len(rows) - len(shown)
    print(f"\n{len(rows)} candidate(s): {sum(r['status'] == 'reliable' for r in rows)} reliable, "
          f"{sum(r['status'] == 'usable' for r in rows)} usable, {n_rej} rejected"
          f"   ({time.time()-tic:.0f} s)\n")
    if shown:
        print(f"{'':4} {'status':9} {'preset':6} {'heard CPA':>10} {'clock':>9} {'speed m/s':>14}"
              f" {'CPA dist m':>15} {'lines':>5}  note")
    for r in shown:
        note = r.get("kind", "") if r["status"] == "reliable" else (r["warnings"] or [""])[0]
        print(f"{r['event']:4} {r['status']:9} {r['preset']:6} {r['t_cpa_heard_s']:9.1f}s "
              f"{r.get('cpa_clock', ''):>9} {r['speed_ms']:7.1f} ±{r['speed_sigma']:<5.1f}"
              f" {r['cpa_slant_m']:7.0f} ±{r['cpa_sigma']:<6.0f} {r['n_lines']:5d}  {note[:70]}")
    good = [r for r in rows if r["status"] == "reliable" and r.get("kind") == "aircraft-like"]
    print(f"\nreliable aircraft-like: {len(good)};  usable for locate.py: "
          f"{sum(r['status'] == 'usable' for r in rows)}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
