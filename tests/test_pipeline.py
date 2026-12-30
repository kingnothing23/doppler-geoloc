"""Round-trip tests: synthesize flyovers with known geometry, recover it.

Run:  python tests/test_pipeline.py          (about 1-2 minutes)
      python tests/test_pipeline.py --quick  (skips the 20-min scan tests)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from doppler_geo import spectro, synth
from doppler_geo.detect import DetectParams, detect_events, refine_event
from doppler_geo.fit import fit_track, fit_tracks
from doppler_geo.physics import emission_time, received_frequency, speed_of_sound


def test_emission_time_inverse():
    c, v, d, tc = 340.0, 80.0, 500.0, 10.0
    te = np.linspace(-50, 70, 200)
    tr = te + np.sqrt(d ** 2 + (v * (te - tc)) ** 2) / c
    assert np.allclose(emission_time(tr, tc, v, d, c), te, atol=1e-9)


def test_fit_clean_curve():
    c = 340.0
    t = np.linspace(0, 120, 600)
    f = received_frequency(t, 95.0, 70.0, 800.0, 58.0, c)
    fit = fit_track(t, f + np.random.default_rng(1).normal(0, 0.05, t.size), c)
    assert abs(fit.speed_ms - 70) < 1
    assert abs(fit.cpa_slant_m - 800) / 800 < 0.05
    assert abs(fit.t_cpa_emit_s - 58) < 0.2
    assert fit.ok, fit.warnings


def test_joint_harmonic_fit():
    c, rng = 340.0, np.random.default_rng(2)
    t1 = np.linspace(0, 300, 500)
    t2 = np.linspace(120, 300, 300)            # 2nd harmonic seen later only
    f1 = received_frequency(t1, 110.0, 130.0, 5000.0, 140.0, c) + rng.normal(0, 0.4, t1.size)
    f2 = received_frequency(t2, 220.0, 130.0, 5000.0, 140.0, c) + rng.normal(0, 0.4, t2.size)
    fit = fit_tracks([(t1, f1, None), (t2, f2, None)], c)
    assert abs(fit.speed_ms - 130) < 3
    assert abs(fit.cpa_slant_m - 5000) / 5000 < 0.06
    assert abs(fit.f0_all_hz[1] / fit.f0_all_hz[0] - 2) < 0.01


def test_partial_sweep_is_flagged():
    c = 340.0
    t = np.linspace(130, 150, 80)              # only 20 s around CPA of a 5 km pass
    f = received_frequency(t, 110.0, 130.0, 5000.0, 140.0, c)
    fit = fit_track(t, f + np.random.default_rng(3).normal(0, 0.3, t.size), c)
    assert not fit.ok


CLOSE_CASES = [  # (v m/s, d m, f0 Hz, noise dB)
    (72, 650, 88, -20),
    (55, 300, 110, -20),
    (90, 1500, 70, -26),
]


def test_close_pass_ridge():
    fs, c = 8000, speed_of_sound(15)
    for v, d, f0, nd in CLOSE_CASES:
        ev = dict(t_cpa=60.0, v=v, d=d, f0=f0)
        y = synth.flyover(fs, 120.0, [ev], c=c, noise_db=nd)
        S = spectro.compute(y, fs)
        tr = spectro.track_ridge(S, (f0 / 1.4, f0 * 1.4))
        fit = fit_track(tr.t, tr.f, c, weights=10 ** (np.clip(tr.snr_db, 0, 30) / 20))
        print(f"  ridge  truth v={v} d={d} | fit v={fit.speed_ms:.1f} d={fit.cpa_slant_m:.0f}"
              f" ok={fit.ok}")
        assert abs(fit.speed_ms - v) / v < 0.03
        assert abs(fit.cpa_slant_m - d) / d < 0.10
        assert abs(fit.t_cpa_emit_s - 60.0) < 0.5


def _faint_scenario(level, seed):
    fs, c, dur = 4000, speed_of_sound(15), 1200.0
    evs = [dict(t_cpa=240.0 - 5500 / c, v=140.0, d=5500.0, f0=118.0, level=0.12 * level,
                harmonics=[1.0, 0.7, 0.4]),
           dict(t_cpa=1160.0 - 2500 / c, v=100.0, d=2500.0, f0=136.0, level=0.07 * level,
                harmonics=[1.0, 0.5, 0.35])]
    y = synth.flyover(fs, dur, evs, c=c, noise_db=-20.0, seed=seed)
    y = y + synth.distractors(fs, dur, seed=seed + 1, level=0.06)
    S = spectro.compute(y, fs, win_s=2.0, hop_s=0.5, fmin=40, fmax=630, smooth_s=4.0)
    events = detect_events(S, c, DetectParams(), log=lambda *_: None)[0]
    return [refine_event(y, fs, ev, c) for ev in events]


def test_scan_faint_jets():
    events = _faint_scenario(1.0, seed=5)
    good = [e for e in events if e.reliable]
    print("  scan:", [(round(e.fit.t_cpa_heard_s, 1), round(e.fit.speed_ms, 1),
                       round(e.fit.cpa_slant_m)) for e in good])
    assert len(good) == 2
    a, b = good
    assert abs(a.fit.speed_ms - 140) < 4 and abs(a.fit.cpa_slant_m - 5500) < 500
    assert abs(b.fit.speed_ms - 100) < 4 and abs(b.fit.cpa_slant_m - 2500) < 300
    assert abs((b.fit.t_cpa_heard_s - a.fit.t_cpa_heard_s) - 920) < 3


def test_scan_no_aircraft():
    events = _faint_scenario(0.0, seed=7)
    assert not any(e.reliable for e in events), "false detection on aircraft-free audio"


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    tests = [test_emission_time_inverse, test_fit_clean_curve, test_joint_harmonic_fit,
             test_partial_sweep_is_flagged, test_close_pass_ridge]
    if not quick:
        tests += [test_scan_faint_jets, test_scan_no_aircraft]
    for t in tests:
        print(t.__name__)
        t()
    print("all tests passed")
