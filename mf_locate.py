"""Matched-filter locate: score the spectrogram directly along the Doppler
curves predicted from ADS-B, for every candidate receiver position and clock
offset. No line detection needed.

    python mf_locate.py VIDEO --adsb adsb/area.csv.gz --clip-start-utc 2026-05-27T04:46:00Z \\
        --center 51.146 -0.205 --radius-km 5 --ground-m 60 --geoid-m 46 --out results/mf_x
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from doppler_geo import audio
from doppler_geo.geo import Frame, load_adsb
from doppler_geo.matched import log_spectrogram, search, passes_near
from doppler_geo import aircraft_db
from doppler_geo.confidence import assess
from locate import parse_utc, fmt_utc


def grid(cx, cy, half, step, z):
    xs = np.arange(cx - half, cx + half + 1e-6, step)
    ys = np.arange(cy - half, cy + half + 1e-6, step)
    X, Y = np.meshgrid(xs, ys)
    return np.stack([X.ravel(), Y.ravel(), np.full(X.size, z)], -1), xs, ys


def build_logspec(files, fs, fmax, t0=None, t1=None, chunk_s=3600.0, pad_s=60.0, log=print,
                  win_s=1.0, hop_s=0.5, smooth_s=0.0):
    """Log spectrogram of one or several consecutive files (parts of one
    recording), computed in chunks to bound memory, on a global 1-s grid
    (clip seconds from the start of the first file)."""
    import subprocess
    durs = []
    for f in files:
        d = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                            "-of", "csv=p=0", f], capture_output=True, text=True).stdout
        durs.append(float(d.strip()))
    starts = np.concatenate([[0.0], np.cumsum(durs)[:-1]])
    total = float(np.sum(durs))
    a0, a1 = (t0 or 0.0), min(t1 or total, total)
    cols, L_parts, logf, dlog = [], [], None, None
    tc = a0
    while tc < a1 - 1:
        te = min(tc + chunk_s, a1)
        lo, hi = max(a0, tc - pad_s), min(a1, te + pad_s)
        segs = []
        for f, st, du in zip(files, starts, durs):          # may span two files
            s0, s1 = max(lo, st), min(hi, st + du)
            if s1 > s0:
                x, fs_ = audio.load_audio(f, fs, s0 - st, s1 - st)
                segs.append(x)
        x = np.concatenate(segs)
        LS = log_spectrogram(x, fs, fmin=50, fmax=fmax, win_s=win_s, hop_s=hop_s, smooth_s=smooth_s, dlog=0.006)
        tt = LS.t + lo
        keep = (tt >= tc) & (tt < te)
        cols.append(tt[keep]); L_parts.append(LS.L[:, keep])
        logf, dlog = LS.logf, LS.dlog
        log(f"  chunk {tc:.0f}-{te:.0f} s done", flush=True)
        tc = te
    from doppler_geo.matched import LogSpec
    return LogSpec(t=np.concatenate(cols), logf=logf, L=np.ascontiguousarray(np.concatenate(L_parts, 1)), dlog=dlog)


def build_clip_logspec(clips_csv, session, base_dir, fs, fmax, win_s=1.0, hop_s=0.5, smooth_s=0.0):
    """Session made of separate clips (one fixed microphone): each clip gets its
    own log spectrogram, placed on a common time axis (seconds since the first
    clip). Returns (LogSpec, clip0_unix, [(t0, t1)] clip spans)."""
    import csv as _csv
    from doppler_geo.matched import LogSpec
    rows = [r for r in _csv.DictReader(open(clips_csv)) if r["session"] == session]
    rows.sort(key=lambda r: r["utc_start"])
    clip0 = parse_utc(rows[0]["utc_start"])
    cols, Ls, spans, logf, dlog = [], [], [], None, None
    for r in rows:
        x, _ = audio.load_audio(os.path.join(base_dir, r["file"]), fs)
        LS = log_spectrogram(x, fs, fmin=50, fmax=fmax, win_s=win_s, hop_s=hop_s,
                             smooth_s=smooth_s, dlog=0.006)
        t0 = parse_utc(r["utc_start"]) - clip0
        cols.append(LS.t + t0); Ls.append(LS.L)
        spans.append((t0, t0 + len(x) / fs))
        logf, dlog = LS.logf, LS.dlog
    t = np.concatenate(cols)
    order = np.argsort(t, kind="stable")
    return (LogSpec(t=t[order], logf=logf, L=np.ascontiguousarray(np.concatenate(Ls, 1)[:, order]), dlog=dlog),
            clip0, spans)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", nargs="*", help="one file, or consecutive parts of one recording")
    ap.add_argument("--clips", help="clips.csv: session made of separate clips (AeroSonicDB)")
    ap.add_argument("--session", help="session name in --clips")
    ap.add_argument("--adsb", required=True)
    ap.add_argument("--clip-start-utc", default=None)
    ap.add_argument("--center", type=float, nargs=2, required=True)
    ap.add_argument("--radius-km", type=float, default=5.0)
    ap.add_argument("--grid-m", type=float, default=500.0)
    ap.add_argument("--fine-m", type=float, default=50.0)
    ap.add_argument("--dt-window", type=float, default=60.0)
    ap.add_argument("--dt-step", type=float, default=3.0)
    ap.add_argument("--t0", type=float, default=None, help="clip seconds to analyse")
    ap.add_argument("--t1", type=float, default=None)
    ap.add_argument("--ground-m", type=float, default=50.0)
    ap.add_argument("--geoid-m", type=float, default=47.0)
    ap.add_argument("--temp", type=float, default=12.0)
    ap.add_argument("--max-range-km", type=float, default=6.0,
                    help="passes considered: aircraft within this of the centre +radius")
    ap.add_argument("--fs", type=int, default=4000)
    ap.add_argument("--fmax", type=float, default=1800.0)
    ap.add_argument("--z0", type=float, default=5.0)
    ap.add_argument("--no-shape", action="store_true", help="disable the flat-curve shape control")
    ap.add_argument("--null-shift", type=float, nargs="*", default=[-300.0, 450.0],
                    help="clock shifts (s) for the control runs; avoid multiples of any circuit period. "
                         "Pass nothing after --null-shift to skip them (the verdict does not need them)")
    ap.add_argument("--no-type-weights", action="store_true",
                    help="give jets the same weight as propellers/helicopters")
    ap.add_argument("--jet-weight", type=float, default=aircraft_db.CLASS_WEIGHT["J"])
    ap.add_argument("--silence-km", type=float, default=0.0,
                    help="silence constraint: a propeller/helicopter passing closer than this "
                         "must be heard, else the candidate is penalised (0 = off)")
    ap.add_argument("--min-frames", type=int, default=30)
    ap.add_argument("--agree-m", type=float, default=1000.0,
                    help="confidence: an aircraft 'agrees' if its own best place is within this distance")
    ap.add_argument("--win", type=float, default=1.0, help="STFT window (s)")
    ap.add_argument("--hop", type=float, default=0.5, help="frame step (s)")
    ap.add_argument("--smooth", type=float, default=0.0, help="time smoothing (s)")
    ap.add_argument("--shape-mode", choices=["reverse", "flat"], default="reverse")
    ap.add_argument("--window-s", type=float, default=150.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    c = 331.3 * np.sqrt(1 + a.temp / 273.15)
    spans = None
    if not a.clips:
        clip0 = parse_utc(a.clip_start_utc)
    tic = time.time()
    off = a.t0 or 0.0
    if a.clips:
        LS, clip0, spans = build_clip_logspec(a.clips, a.session, os.path.dirname(os.path.dirname(os.path.abspath(a.clips))),
                                              a.fs, a.fmax, win_s=a.win, hop_s=a.hop, smooth_s=a.smooth)
        print(f"session {a.session}: {len(spans)} clips, first {fmt_utc(clip0)}", flush=True)
    else:
        LS = build_logspec(a.audio, a.fs, a.fmax, a.t0, a.t1, win_s=a.win, hop_s=a.hop, smooth_s=a.smooth)
    print(f"audio {LS.t[-1]-off:.0f} s, log-spectrogram {LS.L.shape} in {time.time()-tic:.0f} s", flush=True)
    frame = Frame(*a.center)
    zr = a.ground_m + 1.5
    t_lo, t_hi = clip0 + LS.t[0] - a.dt_window - 300, clip0 + LS.t[-1] + a.dt_window + 300
    trajs = load_adsb(a.adsb, frame, a.geoid_m, t_range=(t_lo - 600 - max([abs(v) for v in a.null_shift] or [0]), t_hi + 600 + max([abs(v) for v in a.null_shift] or [0])))
    ctr = np.array([0.0, 0.0, zr])
    reach = (a.max_range_km + a.radius_km) * 1000
    ps = passes_near(trajs, ctr, clip0 + LS.t[0] - a.dt_window, clip0 + LS.t[-1] + a.dt_window, reach, c)
    print(f"{len(trajs)} aircraft, {len(ps)} passes within {reach/1000:.0f} km", flush=True)
    if spans is not None:          # keep passes that can overlap a clip
        def in_clips(t_abs, c0=clip0):
            tc = t_abs - c0
            return any(s0 - 200 - a.dt_window <= tc <= s1 + 200 + a.dt_window for s0, s1 in spans)
        ps = [p for p in ps if in_clips(p[1])]
        _passes_near = passes_near

        def passes_near_clips(*q, **k):
            out = _passes_near(*q, **k)
            c0 = q[2] - LS.t[0] + a.dt_window       # clock used for this call
            return [p for p in out if in_clips(p[1], c0)]
        globals()["passes_near"] = passes_near_clips
        print(f"{len(ps)} passes overlap the clips", flush=True)
    acs = [(i, t) for i, t, _ in ps]
    cw = dict(aircraft_db.CLASS_WEIGHT, J=a.jet_weight)

    def info(plist):
        cls = [aircraft_db.classify(trajs[j].icao24)[1] for j, _ in plist]
        wts = np.ones(len(cls)) if a.no_type_weights else np.array([cw[x] for x in cls])
        ton = np.array([x in aircraft_db.TONAL for x in cls])
        return cls, wts, ton

    def run(plist, c0, Rr, dd):
        _, wts, ton = info(plist)
        return search(LS, trajs, plist, Rr, c0, c, dd, z0=a.z0, max_range_m=12000,
                      shape=not a.no_shape, shape_mode=a.shape_mode, weights=wts, tonal=ton,
                      silence_m=a.silence_km * 1000, min_frames=a.min_frames,
                      window_s=a.window_s, log=lambda *q: None)

    cls, _, _ = info(acs)
    from collections import Counter
    print("passes by class (H heli, P piston, T turboprop, J jet, ? unknown):",
          dict(Counter(cls)), flush=True)
    R, xs, ys = grid(0, 0, a.radius_km * 1000, a.grid_m, zr)
    dts = np.arange(-a.dt_window, a.dt_window + 1e-6, a.dt_step)
    tic = time.time()
    res = run(acs, clip0, R, dts)
    i, d = np.unravel_index(np.argmax(res.score), res.score.shape)
    cls0, w0, _ = info(acs)
    types0 = [aircraft_db.classify(trajs[j].icao24)[0] or trajs[j].icao24 for j, _ in acs]
    conf = assess(res.zmax, R, [trajs[j].icao24 for j, _ in acs], w0, z0=a.z0, agree_m=a.agree_m,
                  f0=res.f0, types=types0, tonal=info(acs)[2])
    print(f"confidence: {conf['n_contrib']} aircraft contribute, {conf['n_consistent']} point independently "
          f"to this place (<{a.agree_m:.0f} m), {conf['n_witnesses']} independent witnesses after merging shared tones, "
          f"leave-one-aircraft-out shift {conf['loo_max_shift_m']:.0f} m, clock at edge: {conf['clock_at_edge']} "
          f"-> {'LOCATED' if conf['located'] else 'NO RELIABLE ANSWER (' + conf['reason'] + ')'}", flush=True)
    print(f"coarse {time.time()-tic:.0f} s: best x={R[i,0]:.0f} y={R[i,1]:.0f} dt={dts[d]:+.0f} score {res.score[i,d]:.1f}"
          f"  (silence penalty {res.penalty[i,d]:.1f}, {int(res.n_silent[i,d])} expected props/helis not heard)", flush=True)
    nulls, null_verdicts = [], []
    for sh in a.null_shift:
        # null: the whole ADS-B clock is wrong by `sh` (curves evaluated at the
        # wrong times). Passes are re-listed for that shifted clock.
        c0 = clip0 + sh
        ps0 = passes_near(trajs, ctr, c0 + LS.t[0] - a.dt_window, c0 + LS.t[-1] + a.dt_window, reach, c)
        r0 = run([(j, t) for j, t, _ in ps0], c0, R, dts)
        nulls.append(float(r0.score.max()))
        pl0 = [(j, t) for j, t, _ in ps0]
        c0f = assess(r0.zmax, R, [trajs[j].icao24 for j, _ in pl0], info(pl0)[1], z0=a.z0, agree_m=a.agree_m,
                     f0=r0.f0, types=[aircraft_db.classify(trajs[j].icao24)[0] or trajs[j].icao24 for j, _ in pl0],
                     tonal=info(pl0)[2])
        null_verdicts.append({"shift_s": sh, "score": float(r0.score.max()), "n_consistent": c0f["n_consistent"],
                              "loo_max_shift_m": c0f["loo_max_shift_m"], "located": c0f["located"]})
        print(f"   control {sh:+.0f} s: score {r0.score.max():.1f}, {c0f['n_consistent']} consistent aircraft, "
              f"-> {'LOCATED (false positive!)' if c0f['located'] else 'no answer'}", flush=True)
        np.save(os.path.join(a.out, f"zmax_null{sh:+.0f}.npy"), r0.zmax.astype(np.float16))
    print(f"null (ADS-B clock shifted by {a.null_shift} s): {[round(v,1) for v in nulls]}", flush=True)
    contrib = [(float(res.zmax[i, d, j]), j) for j in range(len(acs)) if res.zmax[i, d, j] > a.z0]
    contrib.sort(reverse=True)
    keep = [acs[j] for _, j in contrib]
    for z, j in contrib[:15]:
        tj = trajs[acs[j][0]]
        print(f"   z {z:5.1f}  {tj.callsign or tj.icao24:9s} {cls[j]} {aircraft_db.classify(tj.icao24)[0]:4s} pass {fmt_utc(acs[j][1])}  clip {acs[j][1]-clip0-dts[d]:7.0f} s"
              f"  f0 {res.f0[i,d,j]:.0f} Hz  dmin {ps[j][2]:.0f} m", flush=True)
    out = {"coarse": {"x": float(R[i,0]), "y": float(R[i,1]), "dt": float(dts[d]),
                      "score": float(res.score[i,d])}, "null_scores": nulls,
           "confidence": {k: v for k, v in conf.items() if k != "aircraft"},
           "confidence_aircraft": conf["aircraft"], "controls": null_verdicts}
    if keep:
        R2, _, _ = grid(R[i,0], R[i,1], 1.5 * a.grid_m, a.fine_m, zr)
        dts2 = np.arange(dts[d] - a.dt_step, dts[d] + a.dt_step + 1e-6, 0.5)
        # fine stage: contributors, plus every prop/heli pass (silence constraint)
        cls_all = info(acs)[0]
        fine_set = keep + [acs[j] for j in range(len(acs))
                           if cls_all[j] in aircraft_db.TONAL and acs[j] not in keep] \
            if a.silence_km > 0 else keep
        r2 = run(fine_set, clip0, R2, dts2)
        i2, d2 = np.unravel_index(np.argmax(r2.score), r2.score.shape)
        lat, lon = frame.to_ll(R2[i2,0], R2[i2,1])
        print(f"fine: x={R2[i2,0]:.0f} y={R2[i2,1]:.0f} -> {lat:.5f},{lon:.5f}  dt={dts2[d2]:+.1f} s  score {r2.score[i2,d2]:.1f}", flush=True)
        out["fine"] = {"x": float(R2[i2,0]), "y": float(R2[i2,1]), "lat": float(lat), "lon": float(lon),
                       "dt": float(dts2[d2]), "score": float(r2.score[i2,d2]),
                       "clip_start_utc_corrected": fmt_utc(clip0 + float(dts2[d2]))}
        out["contributors"] = [{"callsign": trajs[acs[j][0]].callsign, "icao24": trajs[acs[j][0]].icao24,
                                "pass_utc": fmt_utc(acs[j][1]), "z": z, "f0": float(res.f0[i,d,j])}
                               for z, j in contrib]
    np.save(os.path.join(a.out, "score.npy"), res.score)
    np.save(os.path.join(a.out, "zmax.npy"), res.zmax.astype(np.float16))   # (grid, dt, pass)
    np.save(os.path.join(a.out, "f0.npy"), res.f0.astype(np.float32))
    json.dump([{"callsign": trajs[j].callsign, "icao24": trajs[j].icao24, "t_abs": t, "dmin": dm}
               for j, t, dm in ps], open(os.path.join(a.out, "passes.json"), "w"))
    json.dump(out, open(os.path.join(a.out, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
