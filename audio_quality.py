#!/usr/bin/env python3
"""Audio quality screen for candidate test recordings.

    python audio_quality.py file1 file2 ... [--seconds 1800]

Measures only recording QUALITY, never aircraft content, so it can be run on
a blind test set without spoiling it:
  gust_db     wind on the microphone: per minute, spread (P90 - P10) of the
              per-second energy in 40-300 Hz, median over the recording.
              Heathrow 18/10 (unusable, wind all day) was ~14 dB.
  speech_pct  share of seconds that look like speech: strong 3-8 Hz
              syllable-rate modulation of the 300-3000 Hz band.
  bw_hz       usable bandwidth: highest frequency where the long-term
              spectrum is within 40 dB of its 200-1000 Hz level.
  clip_pct    share of samples at full scale (saturation).
  level_dbfs  overall RMS level.
"""
import argparse
import subprocess

import numpy as np


def decode(path, fs, seconds=None):
    cmd = ["ffmpeg", "-v", "error", "-i", path]
    if seconds:
        cmd += ["-t", str(seconds)]
    cmd += ["-vn", "-ac", "1", "-ar", str(fs), "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32)


def metrics(path, seconds=None):
    fs = 16000
    x = decode(path, fs, seconds)
    n = len(x) // fs
    X = x[: n * fs].reshape(n, fs)
    F = np.abs(np.fft.rfft(X * np.hanning(fs), axis=1)) ** 2
    f = np.fft.rfftfreq(fs, 1 / fs)
    # wind gustiness
    e = 10 * np.log10(F[:, (f > 40) & (f < 300)].sum(1) + 1e-12)
    m = n // 60
    E = e[: m * 60].reshape(m, 60)
    gust = float(np.median(np.percentile(E, 90, 1) - np.percentile(E, 10, 1))) if m else float("nan")
    # speech: syllable-rate modulation of the 300-3000 Hz band envelope (50 ms frames)
    hop = fs // 20
    k = len(x) // hop
    fr = x[: k * hop].reshape(k, hop)
    Fr = np.abs(np.fft.rfft(fr * np.hanning(hop), axis=1)) ** 2
    ff = np.fft.rfftfreq(hop, 1 / fs)
    env = np.log10(Fr[:, (ff > 300) & (ff < 3000)].sum(1) + 1e-12)
    sec = k // 20
    sp = 0
    for s in range(sec):
        w = env[s * 20:(s + 1) * 20]
        if len(w) < 20:
            break
        W = np.abs(np.fft.rfft(w - w.mean())) ** 2       # 1 Hz bins, 0..10 Hz
        tot = W[1:].sum() + 1e-12
        if W[3:9].sum() / tot > 0.6 and np.std(w) > 0.25:
            sp += 1
    speech = 100.0 * sp / max(sec, 1)
    # bandwidth
    P = 10 * np.log10(F.mean(0) + 1e-20)
    ref = np.median(P[(f > 200) & (f < 1000)])
    ok = np.where(P > ref - 40)[0]
    bw = float(f[ok[-1]]) if len(ok) else float("nan")
    clip = 100.0 * float(np.mean(np.abs(x) > 0.99))
    lvl = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12)
    return dict(seconds=n, gust_db=gust, speech_pct=speech, bw_hz=bw, clip_pct=clip,
                level_dbfs=lvl)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--seconds", type=float, help="only analyse the first N seconds")
    a = ap.parse_args()
    print(f"{'file':38} {'min':>5} {'gust dB':>8} {'speech%':>8} {'bw Hz':>7} {'clip%':>6} {'dBFS':>6}")
    for p in a.files:
        try:
            r = metrics(p, a.seconds)
        except Exception as e:  # noqa: BLE001
            print(f"{p[-38:]:38} error: {e}")
            continue
        print(f"{p.split('/')[-1][-38:]:38} {r['seconds']/60:5.0f} {r['gust_db']:8.1f} "
              f"{r['speech_pct']:8.1f} {r['bw_hz']:7.0f} {r['clip_pct']:6.2f} {r['level_dbfs']:6.1f}")


if __name__ == "__main__":
    main()
