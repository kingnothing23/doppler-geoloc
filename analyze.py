#!/usr/bin/env python3
"""Measure an aircraft flyover in a video/audio clip.

Example:
    python analyze.py clip.mp4 --t0 10 --t1 70 --temp 12 --out results/
    python analyze.py clip.mp4 --band 70 120          # force a frequency band

Manual mode for ONE flyover you picked by eye. For long recordings, use
scan.py, which finds all flyovers automatically.

Outputs <out>/<name>_fit.json and <name>_fit.png with speed, CPA slant
distance and CPA time -- the inputs to the candidate-location search.
"""
import argparse
import json
import os

import numpy as np

from doppler_geo import audio, spectro
from doppler_geo.fit import fit_track
from doppler_geo.physics import speed_of_sound
from doppler_geo.plot import diagnostic


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="video or audio file")
    ap.add_argument("--t0", type=float, help="start of flyover window (s)")
    ap.add_argument("--t1", type=float, help="end of flyover window (s)")
    ap.add_argument("--band", type=float, nargs=2, metavar=("FMIN", "FMAX"),
                    help="frequency band containing ONE harmonic of the flyover")
    ap.add_argument("--temp", type=float, default=15.0, help="air temperature (C)")
    ap.add_argument("--fs", type=int, default=8000, help="analysis sample rate")
    ap.add_argument("--win", type=float, default=1.0, help="STFT window (s)")
    ap.add_argument("--hop", type=float, default=0.1, help="STFT hop (s)")
    ap.add_argument("--smooth", type=float, default=0.0,
                    help="power averaging (s); 3-4 helps on faint distant jets")
    ap.add_argument("--min-snr", type=float, default=6.0, help="ridge SNR gate (dB)")
    ap.add_argument("--out", default="results", help="output folder")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    name = os.path.splitext(os.path.basename(a.input))[0]
    x, fs = audio.load_audio(a.input, fs=a.fs)
    S = spectro.compute(x, fs, win_s=a.win, hop_s=a.hop, smooth_s=a.smooth)
    band = tuple(a.band) if a.band else spectro.auto_band(S, t0=a.t0, t1=a.t1)
    tr = spectro.track_ridge(S, band, t0=a.t0, t1=a.t1, min_snr_db=a.min_snr)
    if not a.band:  # widen if the ridge is pinned against a band edge
        for _ in range(3):
            edge = 0.02 * (band[1] - band[0])
            lo_hit = np.mean(tr.f < band[0] + edge) > 0.05
            hi_hit = np.mean(tr.f > band[1] - edge) > 0.05
            if not (lo_hit or hi_hit):
                break
            band = (band[0] / 1.15 if lo_hit else band[0],
                    band[1] * 1.15 if hi_hit else band[1])
            tr = spectro.track_ridge(S, band, t0=a.t0, t1=a.t1, min_snr_db=a.min_snr)
    c = speed_of_sound(a.temp)
    w = 10 ** (np.clip(tr.snr_db, 0, 40) / 20)
    fit = fit_track(tr.t, tr.f, c, weights=w)

    warn = fit.warnings
    res = fit.to_dict()
    res.update(input=a.input, band_hz=list(band),
               track_span_s=[float(tr.t.min()), float(tr.t.max())])
    with open(os.path.join(a.out, f"{name}_fit.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    diagnostic(S, tr, fit, os.path.join(a.out, f"{name}_fit.png"))

    s = fit.sigma
    print(f"band            {band[0]:.0f}-{band[1]:.0f} Hz, {fit.n_points} track points")
    print(f"rest frequency  {fit.f0_hz:8.2f} ± {s['f0_hz']:.2f} Hz")
    print(f"speed           {fit.speed_ms:8.1f} ± {s['speed_ms']:.1f} m/s  "
          f"({fit.speed_ms*1.9438:.0f} kt)")
    print(f"CPA slant dist  {fit.cpa_slant_m:8.0f} ± {s['cpa_slant_m']:.0f} m")
    print(f"CPA heard at    {fit.t_cpa_heard_s:8.2f} ± {s['t_cpa_s']:.2f} s (clip time)")
    print(f"fit rms         {fit.rms_hz:8.3f} Hz")
    if warn:
        print("\nUNRELIABLE FIT, do not use these numbers:")
        for w_ in warn:
            print("  -", w_)
    else:
        print("quality checks  passed")
    print(f"-> {a.out}/{name}_fit.json, {name}_fit.png")


if __name__ == "__main__":
    main()
