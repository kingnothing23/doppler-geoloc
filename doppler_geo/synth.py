"""Physically consistent synthetic flyover audio, for testing the pipeline.

Each sample's emission time is solved exactly, so phase, Doppler shift and
1/r spreading all come from the same geometry the fitter assumes.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .physics import emission_time


def pink_noise(n: int, rng) -> np.ndarray:
    # Paul Kellet-style IIR approximation of 1/f noise
    b = [0.049922035, -0.095993537, 0.050612699, -0.004408786]
    a = [1, -2.494956002, 2.017265875, -0.522189400]
    x = lfilter(b, a, rng.standard_normal(n))
    return x / np.std(x)


def flyover(fs: int, duration: float, events: list[dict], c: float = 340.0,
            noise_db: float = -25.0, hum_hz: float | None = 50.0,
            seed: int = 0) -> np.ndarray:
    """events: dicts with t_cpa (emission, s), v (m/s), d (m), f0 (Hz),
    optional harmonics (list of amplitudes, index 0 = fundamental),
    level (linear amplitude at CPA)."""
    rng = np.random.default_rng(seed)
    tr = np.arange(int(duration * fs)) / fs
    y = np.zeros_like(tr)
    for ev in events:
        te = emission_time(tr, ev["t_cpa"], ev["v"], ev["d"], c)
        tau = te - ev["t_cpa"]
        r = np.sqrt(ev["d"] ** 2 + (ev["v"] * tau) ** 2)
        amp = ev.get("level", 1.0) * ev["d"] / r
        # mild atmospheric/high-frequency loss with distance
        harm = ev.get("harmonics", [1.0, 0.6, 0.4, 0.25])
        for k, a in enumerate(harm, start=1):
            loss = np.exp(-1e-6 * (k * ev["f0"]) * r)
            phase = rng.uniform(0, 2 * np.pi)
            y += a * amp * loss * np.sin(2 * np.pi * k * ev["f0"] * te + phase)
        # broadband engine noise riding on the same envelope
        y += 0.15 * amp * pink_noise(len(tr), rng)
    y += 10 ** (noise_db / 20) * pink_noise(len(tr), rng)
    if hum_hz:
        y += 0.05 * np.sin(2 * np.pi * hum_hz * tr)
    return y.astype(np.float32)


def distractors(fs: int, duration: float, seed: int = 1, speech_frac: float = 0.25,
                birds_per_min: float = 6.0, gusts_per_min: float = 1.0,
                level: float = 0.5) -> np.ndarray:
    """Non-aircraft sounds that a real outdoor recording contains.

    speech  talk spurts of 0.15-0.4 s syllables: harmonic stacks (F0 90-220
            Hz) with jittery, gliding pitch -> short wiggly lines
    birds   chirps 1.5-6 kHz plus a few low warbles, < 1 s each
    gusts   low-frequency broadband rumble lasting a few seconds
    """
    rng = np.random.default_rng(seed)
    n = int(duration * fs)
    y = np.zeros(n)
    t_all = np.arange(n) / fs
    # speech: talk spurts covering ~speech_frac of the time
    t = 0.0
    while t < duration:
        t += rng.exponential(8.0)
        spurt = rng.uniform(1.5, 6.0)
        if rng.random() > speech_frac * 3:
            t += spurt
            continue
        f0 = rng.uniform(90, 220)
        s_end = min(duration, t + spurt)
        while t < s_end:
            dur = rng.uniform(0.15, 0.4)
            a, b = int(t * fs), min(n, int((t + dur) * fs))
            if b <= a:
                break
            tt = t_all[a:b] - t
            glide = f0 * (1 + rng.uniform(-0.15, 0.15) * tt / dur
                          + 0.02 * np.sin(2 * np.pi * rng.uniform(3, 7) * tt))
            ph = 2 * np.pi * np.cumsum(glide) / fs
            env = np.sin(np.pi * tt / dur) ** 2
            syl = sum((0.8 / k) * np.sin(k * ph) for k in range(1, 15))
            y[a:b] += level * env * syl
            t += dur + rng.uniform(0.02, 0.15)
            f0 *= rng.uniform(0.93, 1.07)
    # birds
    for _ in range(int(birds_per_min * duration / 60)):
        t0 = rng.uniform(0, duration - 1)
        dur = rng.uniform(0.05, 0.6)
        a, b = int(t0 * fs), min(n, int((t0 + dur) * fs))
        tt = t_all[a:b] - t0
        fc = rng.uniform(1500, 0.45 * fs) if rng.random() < 0.8 else rng.uniform(300, 900)
        fq = fc * (1 + 0.3 * np.sin(2 * np.pi * rng.uniform(5, 30) * tt))
        y[a:b] += 0.3 * level * np.sin(np.pi * tt / dur) * np.sin(2 * np.pi * np.cumsum(fq) / fs)
    # wind gusts
    for _ in range(int(gusts_per_min * duration / 60)):
        t0 = rng.uniform(0, duration - 5)
        dur = rng.uniform(2, 8)
        a, b = int(t0 * fs), min(n, int((t0 + dur) * fs))
        rumble = np.cumsum(rng.standard_normal(b - a))
        rumble -= np.convolve(rumble, np.ones(400) / 400, mode="same")
        rumble /= np.std(rumble) + 1e-9
        y[a:b] += level * np.sin(np.pi * (t_all[a:b] - t0) / dur) ** 2 * rumble
    return y.astype(np.float32)
