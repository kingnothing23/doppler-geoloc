#!/usr/bin/env python3
"""Make synthetic test recordings with known truth.

    python make_test_clip.py --scenario close-prop --out testdata
        60 s, one loud propeller pass at 650 m (the easy case)
    python make_test_clip.py --scenario faint-jets --out testdata
        20 min ambient recording, two distant jets heard 920 s apart (like
        the video's example 1), tones barely above the noise, with speech,
        birds and wind gusts on top
    python make_test_clip.py --scenario faint-jets --level 0.5   # 6 dB fainter

Writes <scenario>.wav, <scenario>.mp4 (AAC audio, like a phone video) and
<scenario>_truth.json.
"""
import argparse
import json
import os
import subprocess

from doppler_geo import audio, synth
from doppler_geo.physics import speed_of_sound

# t_heard = when the listener hears closest approach (clip time)
SCENARIOS = {
    "close-prop": dict(
        dur=60.0, noise_db=-20.0, distract=0.0,
        events=[dict(t_heard=31.9, v=72.0, d=650.0, f0=88.0, level=1.0)]),
    "faint-jets": dict(
        dur=1200.0, noise_db=-20.0, distract=0.06,
        events=[
            # jet 1: fast and far (video: 130-154 m/s, 4.3-7.8 km)
            dict(t_heard=240.0, v=140.0, d=5500.0, f0=118.0, level=0.12,
                 harmonics=[1.0, 0.7, 0.4]),
            # jet 2: slower, closer, heard 920 s later (video: 88-110 m/s, 1.4-4.7 km)
            dict(t_heard=1160.0, v=100.0, d=2500.0, f0=136.0, level=0.07,
                 harmonics=[1.0, 0.5, 0.35]),
        ]),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=SCENARIOS, default="close-prop")
    ap.add_argument("--out", default="testdata")
    ap.add_argument("--level", type=float, default=1.0,
                    help="scale aircraft loudness (0.5 = 6 dB fainter)")
    ap.add_argument("--temp", type=float, default=15.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    sc = SCENARIOS[a.scenario]
    os.makedirs(a.out, exist_ok=True)
    fs = 16000
    c = speed_of_sound(a.temp)
    evs = []
    for e in sc["events"]:
        e = dict(e)
        e["level"] *= a.level
        e["t_cpa"] = e.pop("t_heard") - e["d"] / c      # emission time
        evs.append(e)
    y = synth.flyover(fs, sc["dur"], evs, c=c, noise_db=sc["noise_db"], seed=a.seed)
    if sc["distract"]:
        y = y + synth.distractors(fs, sc["dur"], seed=a.seed + 1, level=sc["distract"])
    base = os.path.join(a.out, a.scenario)
    audio.save_wav(base + ".wav", y, fs)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    f"color=c=black:s=160x120:r=5:d={sc['dur']}", "-i", base + ".wav",
                    "-c:v", "libx264", "-c:a", "aac", "-b:a", "128k",
                    "-shortest", base + ".mp4"], check=True)
    truth = {"c": float(c), "events": [
        dict(v=e["v"], d=e["d"], f0=e["f0"], t_cpa=float(e["t_cpa"]),
             t_cpa_heard=float(e["t_cpa"] + e["d"] / c)) for e in evs]}
    with open(base + "_truth.json", "w") as fh:
        json.dump(truth, fh, indent=2)
    print(f"wrote {base}.wav / .mp4")
    for e in truth["events"]:
        print(f"  truth: v={e['v']:.0f} m/s  d={e['d']:.0f} m  "
              f"heard CPA={e['t_cpa_heard']:.1f} s  f0={e['f0']:.0f} Hz")


if __name__ == "__main__":
    main()
