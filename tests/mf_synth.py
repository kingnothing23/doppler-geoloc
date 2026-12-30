"""Synthetic test of the matched filter.

Receiver at a known spot; 3 audible aircraft with faint tones (below what
scan.py can detect), 5 silent aircraft that are in the ADS-B data but not
in the audio, speech/birds/wind. Clock off by 13 s.
"""
import os
import sys
import time

import os, tempfile
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from doppler_geo import synth
from doppler_geo.geo import Trajectory
from doppler_geo.matched import log_spectrogram, search

C = 340.3
FS = 4000
DUR = 1200.0
T0 = 1.78e9                      # absolute time of clip second 0 (truth)
RX = np.array([1300.0, -900.0, 60.0 + 1.5])


def traj(name, t0, p0, v, climb=0.0, turn=0.0, dur=900):
    t = np.arange(t0, t0 + dur, 1.0)
    sp = np.hypot(*v)
    ang = np.arctan2(v[1], v[0]) + np.radians(turn) * (t - t0)
    vx, vy, vz = sp * np.cos(ang), sp * np.sin(ang), np.full(len(t), climb)
    P = np.stack([p0[0] + np.cumsum(vx), p0[1] + np.cumsum(vy), p0[2] + np.cumsum(vz)], -1)
    return Trajectory(name, name, t, P, np.stack([vx, vy, vz], -1), np.zeros(len(t), bool))


def render(tj, f0, harm, level, rng):
    """Received signal at RX from a source on trajectory tj (exact emission times)."""
    tr = T0 + np.arange(int(DUR * FS)) / FS
    te = tr.copy()
    for _ in range(5):
        pos, _, valid = tj.at(te)
        te = tr - np.linalg.norm(pos - RX, axis=-1) / C
    pos, _, valid = tj.at(te)
    r = np.maximum(np.linalg.norm(pos - RX, axis=-1), 1.0)
    amp = np.where(valid, level * 1000.0 / r, 0.0)
    y = np.zeros_like(tr)
    for k, a in enumerate(harm, 1):
        y += a * amp * np.sin(2 * np.pi * k * f0 * te + rng.uniform(0, 6.28))
    return y


def scenario(level=1.0, seed=0):
    rng = np.random.default_rng(seed)
    A = traj("A_approach", T0 + 60, (-30000, -1500, 1700), (72, 2), climb=-3.4)
    B = traj("B_departure", T0 + 420, (-2000, 1500, 70), (10, -78), climb=8.0, turn=0.03)
    Cj = traj("C_high", T0 + 600, (12000, -20000, 6000), (-95, 120))
    silent = [traj("S1", T0 + 100, (-20000, 4000, 900), (80, -5), climb=-2),
              traj("S2", T0 + 300, (8000, 9000, 2500), (-60, -90)),
              traj("S3", T0 + 500, (-6000, -12000, 4000), (40, 110)),
              traj("S4", T0 + 800, (15000, 2000, 1200), (-120, 0)),
              traj("S5", T0 + 200, (0, 15000, 3500), (5, -150))]
    y = (render(A, 92.0, [1, .6, .4], 0.010 * level, rng)
         + render(B, 118.0, [1, .7], 0.006 * level, rng)
         + render(Cj, 71.0, [1, .8, .5], 0.020 * level, rng))
    y = y + 0.1 * synth.pink_noise(len(y), rng)
    y = y + synth.distractors(FS, DUR, seed=seed + 1, level=0.06)
    return y.astype(np.float32), [A, B, Cj] + silent


def main():
    level = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
    y, trajs = scenario(level)
    claimed0 = T0 + 13.0                         # clock is wrong by +13 s
    tic = time.time()
    LS = log_spectrogram(y, FS, fmin=50, fmax=1800, win_s=1.0, hop_s=1.0, smooth_s=2.0,
                         dlog=0.006)
    print(f"log-spectrogram {LS.L.shape} in {time.time()-tic:.0f} s")
    xs = np.arange(-5000, 5001, 500.0)
    X, Y = np.meshgrid(xs, xs)
    R = np.stack([X.ravel(), Y.ravel(), np.full(X.size, RX[2])], -1)
    dts = np.arange(-30, 31, 2.0)
    tic = time.time()
    res = search(LS, trajs, list(range(len(trajs))), R, claimed0, C, dts, log=lambda *a: None)
    i, d = np.unravel_index(np.argmax(res.score), res.score.shape)
    print(f"coarse search {time.time()-tic:.0f} s: best ({R[i,0]:.0f},{R[i,1]:.0f}) "
          f"truth ({RX[0]:.0f},{RX[1]:.0f}) err {np.hypot(R[i,0]-RX[0], R[i,1]-RX[1]):.0f} m; "
          f"clock {res.dts[d]:+.0f} s (truth -13); score {res.score[i,d]:.1f}")
    print("per-aircraft z at best:", {trajs[a].icao24: round(float(res.zmax[i, d, j]), 1)
                                      for j, a in enumerate(res.ac)})
    # null test: ADS-B shifted by 7 minutes
    nulls = []
    for sh in (-420, 420):
        res0 = search(LS, trajs, list(range(len(trajs))), R, claimed0 + sh, C, dts,
                      log=lambda *a: None)
        nulls.append(res0.score.max())
    print(f"null (ADS-B shifted ±7 min): best scores {[round(float(v),1) for v in nulls]}")
    # refine
    xs2 = np.arange(R[i, 0] - 600, R[i, 0] + 601, 50.0)
    ys2 = np.arange(R[i, 1] - 600, R[i, 1] + 601, 50.0)
    X2, Y2 = np.meshgrid(xs2, ys2)
    R2 = np.stack([X2.ravel(), Y2.ravel(), np.full(X2.size, RX[2])], -1)
    dts2 = np.arange(res.dts[d] - 3, res.dts[d] + 3.01, 0.5)
    tic = time.time()
    r2 = search(LS, trajs, [a for j, a in enumerate(res.ac) if res.zmax[i, d, j] > 5],
                R2, claimed0, C, dts2, log=lambda *a: None)
    i2, d2 = np.unravel_index(np.argmax(r2.score), r2.score.shape)
    print(f"refine {time.time()-tic:.0f} s: best ({R2[i2,0]:.0f},{R2[i2,1]:.0f}) err "
          f"{np.hypot(R2[i2,0]-RX[0], R2[i2,1]-RX[1]):.0f} m; clock {r2.dts[d2]:+.1f} s")
    np.save(os.path.join(tempfile.gettempdir(), "mf_audio.npy"), y)


if __name__ == "__main__":
    main()
