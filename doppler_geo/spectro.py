"""Spectrogram, line enhancement and single-band ridge tracking.

Three views of the same STFT, all in dB:

  raw    10*log10(power)
  white  raw minus a slowly varying per-bin background (block medians over
         `bg_s` seconds). Removes stationary hum / steady noise floor, and
         unlike a whole-clip median it does not erase a tone that is present
         for most of a short clip, and it follows a changing background in
         multi-hour recordings.
  line   white minus a local median across frequency (+-`line_hz`). A
         broadband burst (speech, wind, a door) lifts all neighbouring bins
         together and cancels out; a narrow tonal line (aircraft) survives.
         This is the view used for detection.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import stft


@dataclass
class Spectrogram:
    t: np.ndarray        # frame centres (s)
    f: np.ndarray        # bin frequencies (Hz)
    raw: np.ndarray      # dB, shape (F, T), float32
    white: np.ndarray    # dB above slow per-bin background
    line: np.ndarray     # dB above local spectral neighbourhood
    win_s: float = 1.0   # STFT window length (frequency resolution ~ 1/win_s)

    @property
    def dt(self):
        return float(self.t[1] - self.t[0]) if len(self.t) > 1 else 0.1

    @property
    def df(self):
        return float(self.f[1] - self.f[0])


def _background(raw: np.ndarray, frames_per_block: int) -> np.ndarray:
    """Per-bin median in blocks of time, linearly interpolated between blocks."""
    F, T = raw.shape
    nb = max(1, int(np.ceil(T / frames_per_block)))
    if nb == 1:
        return np.median(raw, axis=1, keepdims=True).repeat(T, axis=1)
    centres, meds = [], []
    for b in range(nb):
        a, e = b * frames_per_block, min(T, (b + 1) * frames_per_block)
        if e - a < frames_per_block // 3 and meds:   # merge short tail block
            continue
        centres.append(0.5 * (a + e - 1))
        meds.append(np.median(raw[:, a:e], axis=1))
    meds = np.stack(meds, axis=1)
    if meds.shape[1] == 1:
        return meds.repeat(T, axis=1)
    out = np.empty_like(raw)
    x = np.arange(T)
    for i in range(F):
        out[i] = np.interp(x, centres, meds[i])
    return out


def compute(x: np.ndarray, fs: int, win_s: float = 1.0, hop_s: float = 0.1,
            fmin: float = 0.0, fmax: float = 2000.0, zero_pad: int = 2,
            bg_s: float = 120.0, line_hz: float = 8.0,
            smooth_s: float = 0.0) -> Spectrogram:
    """STFT with Hann window + the three dB views (see module doc).

    Longer `win_s` -> finer frequency resolution and more gain on faint
    steady tones, but smears fast sweeps. 1 s suits close passes, 2-4 s
    suits distant jets whose sweep lasts minutes.
    `smooth_s` averages power over that many seconds before taking dB
    (linear domain): cuts the frame-to-frame noise on faint, slowly moving
    lines at the cost of smearing fast sweeps.
    """
    nperseg = int(round(win_s * fs))
    hop = max(1, int(round(hop_s * fs)))
    nfft = int(2 ** np.ceil(np.log2(nperseg * max(1, zero_pad))))
    f, t, X = stft(x, fs=fs, window="hann", nperseg=nperseg,
                   noverlap=nperseg - hop, nfft=nfft, boundary=None,
                   padded=False)
    keep = (f >= fmin) & (f <= fmax)
    f = f[keep]
    P = (np.abs(X[keep]) ** 2).astype(np.float32)
    del X
    dt = t[1] - t[0] if len(t) > 1 else hop_s
    if smooth_s > 0:
        n = max(1, int(round(smooth_s / dt)))
        if n > 1:
            P = uniform_filter1d(P, size=n, axis=1, mode="nearest")
    raw = (10 * np.log10(P + 1e-20)).astype(np.float32)
    del P
    bg = _background(raw, max(4, int(round(bg_s / dt))))
    white = raw - bg
    del bg
    df = f[1] - f[0]
    k = max(3, int(round(2 * line_hz / df)) | 1)
    line = white - median_filter(white, size=(k, 1), mode="nearest")
    return Spectrogram(t=t, f=f, raw=raw, white=white.astype(np.float32),
                       line=line.astype(np.float32), win_s=float(win_s))


def noise_sigma(S: Spectrogram, fmin=40.0, fmax=None) -> float:
    """Robust std (MAD) of the line view = detection noise level in dB."""
    fm = (S.f >= fmin) & (S.f <= (fmax or S.f[-1]))
    v = S.line[fm][:, :: max(1, S.line.shape[1] // 2000)].ravel()
    return float(1.4826 * np.median(np.abs(v - np.median(v))))


@dataclass
class Track:
    t: np.ndarray        # times (s) of valid frames
    f: np.ndarray        # sub-bin refined frequency (Hz)
    snr_db: np.ndarray   # line-view level of the ridge per frame (dB)
    band: tuple[float, float]

    @property
    def duration(self):
        return float(self.t[-1] - self.t[0]) if len(self.t) > 1 else 0.0


def _parabolic(col: np.ndarray, b: int) -> float:
    if 0 < b < len(col) - 1:
        y0, y1, y2 = col[b - 1], col[b], col[b + 1]
        den = y0 - 2 * y1 + y2
        if den != 0:
            return float(np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5))
    return 0.0


def auto_band(S: Spectrogram, fmin: float = 40.0, fmax: float = 1500.0,
              t0: float | None = None, t1: float | None = None,
              span: float = 1.5) -> tuple[float, float]:
    """Band around the strongest persistent tone in the line view."""
    tm = np.ones_like(S.t, dtype=bool)
    if t0 is not None:
        tm &= S.t >= t0
    if t1 is not None:
        tm &= S.t <= t1
    fm = (S.f >= fmin) & (S.f <= fmax)
    prof = np.percentile(S.line[np.ix_(fm, tm)], 90, axis=1)
    fpk = S.f[fm][int(np.argmax(prof))]
    return float(fpk / span), float(fpk * span)


def track_ridge(S: Spectrogram, band: tuple[float, float],
                max_slew_hz_s: float = 15.0, jump_penalty: float = 1.5,
                t0: float | None = None, t1: float | None = None,
                min_snr_db: float = 6.0) -> Track:
    """Follow one tonal line through `band` with Viterbi dynamic programming.

    Score = line-view dB along the path minus `jump_penalty` dB per Hz of
    jump, with a hard cap on slew (Hz/s). Frames are refined to sub-bin
    precision; frames below `min_snr_db` are dropped and the longest
    well-supported span (gaps <= 2 s) is kept.
    """
    fm = (S.f >= band[0]) & (S.f <= band[1])
    tm = np.ones_like(S.t, dtype=bool)
    if t0 is not None:
        tm &= S.t >= t0
    if t1 is not None:
        tm &= S.t <= t1
    fi = np.where(fm)[0]
    ti = np.where(tm)[0]
    W = S.line[np.ix_(fi, ti)].astype(float)
    Fb, Tb = W.shape
    kmax = max(1, int(np.ceil(max_slew_hz_s * S.dt / S.df)))
    jp = jump_penalty * S.df   # penalty scales with Hz, not bins

    score = W[:, 0].copy()
    back = np.zeros((Fb, Tb), dtype=np.int32)
    idx = np.arange(Fb)
    for j in range(1, Tb):
        best = np.full(Fb, -np.inf)
        arg = np.zeros(Fb, dtype=np.int32)
        for k in range(-kmax, kmax + 1):
            src = idx - k
            ok = (src >= 0) & (src < Fb)
            cand = np.full(Fb, -np.inf)
            cand[ok] = score[src[ok]] - jp * abs(k)
            better = cand > best
            best[better] = cand[better]
            arg[better] = src[better]
        score = best + W[:, j]
        back[:, j] = arg
    path = np.zeros(Tb, dtype=np.int32)
    path[-1] = int(np.argmax(score))
    for j in range(Tb - 1, 0, -1):
        path[j - 1] = back[path[j], j]

    freqs = np.empty(Tb)
    snr = np.empty(Tb)
    for j, b in enumerate(path):
        freqs[j] = S.f[fi[b]] + _parabolic(W[:, j], b) * S.df
        snr[j] = W[b, j]

    good = snr >= min_snr_db
    gap = max(1, int(round(2.0 / S.dt)))
    runs, start, last = [], None, None
    for j in np.where(good)[0]:
        if start is None:
            start = last = j
        elif j - last <= gap:
            last = j
        else:
            runs.append((start, last))
            start = last = j
    if start is not None:
        runs.append((start, last))
    if not runs:
        raise RuntimeError("No tonal track above SNR threshold in this band")
    a, b = max(runs, key=lambda r: r[1] - r[0])
    sel = np.zeros(Tb, dtype=bool)
    sel[a:b + 1] = True
    sel &= good
    return Track(t=S.t[ti][sel], f=freqs[sel], snr_db=snr[sel],
                 band=(float(band[0]), float(band[1])))
