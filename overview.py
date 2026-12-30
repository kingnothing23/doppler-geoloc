#!/usr/bin/env python3
"""Spectrogram images of a whole recording, to look for flyovers by eye.

    python overview.py clip.mp4 --out results                 # line view (default)
    python overview.py clip.mp4 --view raw                    # plain dB
    python overview.py long.wav --chunk 300 --win 2 --smooth 4   # faint, distant jets

Views:
  line   (default) broadband sounds (speech, wind) cancelled, narrow tones
         kept: best for spotting aircraft lines under talking
  white  slow background removed per frequency
  raw    plain power in dB

Look for smooth lines that slide DOWN in frequency over tens of seconds to
minutes, often with parallel copies (harmonics). Speech is short (< 1 s)
wiggly fragments. Or skip the eyeballing: scan.py finds them for you.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from doppler_geo import audio, spectro


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--view", choices=["line", "white", "raw"], default="line")
    ap.add_argument("--raw", action="store_true", help="same as --view raw")
    ap.add_argument("--fmin", type=float, default=40)
    ap.add_argument("--fmax", type=float, default=1000)
    ap.add_argument("--chunk", type=float, default=180, help="seconds per image")
    ap.add_argument("--win", type=float, default=1.0, help="STFT window (s)")
    ap.add_argument("--smooth", type=float, default=0.0, help="power averaging (s)")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    view = "raw" if a.raw else a.view

    os.makedirs(a.out, exist_ok=True)
    name = os.path.splitext(os.path.basename(a.input))[0]
    fs = int(max(2000, 2 ** np.ceil(np.log2(2.2 * a.fmax))))
    x, fs = audio.load_audio(a.input, fs=fs)
    hop = 0.1 if a.win <= 1 else 0.25
    S = spectro.compute(x, fs, win_s=a.win, hop_s=hop, fmin=a.fmin * 0.8,
                        fmax=a.fmax * 1.05, smooth_s=a.smooth)
    Z = {"line": S.line, "white": S.white, "raw": S.raw}[view]
    fm = (S.f >= a.fmin) & (S.f <= a.fmax)
    lo_p = 20 if view == "raw" else 40
    vmin, vmax = np.percentile(Z[fm][:, ::max(1, Z.shape[1] // 3000)], [lo_p, 99.7])
    dur = len(x) / fs
    n = int(np.ceil(dur / a.chunk))
    for i in range(n):
        lo, hi = i * a.chunk, min(dur, (i + 1) * a.chunk)
        tm = (S.t >= lo) & (S.t <= hi)
        if tm.sum() < 2:
            continue
        fig, ax = plt.subplots(figsize=(16, 7))
        ax.pcolormesh(S.t[tm], S.f[fm], Z[np.ix_(fm, tm)], shading="auto",
                      cmap="magma", vmin=vmin, vmax=vmax)
        ax.set_yscale("log")
        ticks = [t for t in (50, 75, 100, 150, 200, 300, 400, 600, 800, 1000)
                 if a.fmin <= t <= a.fmax]
        ax.set_yticks(ticks)
        ax.set_yticklabels([str(t) for t in ticks])
        step = 10 if a.chunk <= 300 else 60
        ax.set_xticks(np.arange(np.ceil(lo / step) * step, hi, step), minor=True)
        ax.grid(which="both", axis="x", color="w", alpha=0.15)
        ax.set_xlabel("Clip time (s)")
        ax.set_ylabel("Frequency (Hz, log)")
        ax.set_title(f"{name}  {lo:.0f}-{hi:.0f} s  ({view} view, win {a.win}s"
                     f"{f', smooth {a.smooth}s' if a.smooth else ''})")
        fig.tight_layout()
        p = os.path.join(a.out, f"{name}_overview_{view}_{i:02d}.png")
        fig.savefig(p, dpi=110)
        plt.close(fig)
        print(p)


if __name__ == "__main__":
    main()
