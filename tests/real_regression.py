#!/usr/bin/env python3
"""Regression run on the real recordings collected so far.

    python tests/real_regression.py --dir videostests --gatwick work/gatwick_8k.flac

Runs scan.py (auto mode) on each file present and checks what we expect
from manual inspection. NOTE: these recordings were used while developing
the detector, so passing here is a regression check, not an independent
measure of performance (new, unseen recordings are needed for that).
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# name -> (file, extra scan args, check function, description)
def n_air(ev, statuses=("reliable",)):
    return [e for e in ev if e["status"] in statuses and e.get("kind") == "aircraft-like"]

def near(ev, t, tol=6, statuses=("reliable", "usable")):
    return [e for e in ev if e["status"] in statuses and abs(e.get("t_cpa_heard_s", -1e9) - t) <= tol]

CASES = [
    ("test", "test.mp4", [], lambda ev: len(n_air(ev, ("reliable", "usable"))) == 0,
     "21 s, talking, no aircraft -> nothing"),
    ("test2", "test2.mp4", [], lambda ev: len(n_air(ev, ("reliable", "usable"))) == 0,
     "drone close to the mic -> no aircraft"),
    ("test3", "test3.mp4", [],
     lambda ev: all(abs(e["t_cpa_heard_s"] - 1454) < 5 for e in n_air(ev)),
     "compilation with cuts: no reliable aircraft except the genuine close pass "
     "at ~1454 s (two harmonics, checked by eye)"),
    ("test4", "test4.mp4", [], lambda ev: all(near(ev, t, 15) for t in (41, 440, 735)),
     "3 audible aircraft at ~41 s, ~440 s, ~735 s -> all found (reliable or usable)"),
    ("forest", "forest.mp4", [], lambda ev: len(n_air(ev)) == 0,
     "2 h forest ambience, no aircraft -> no reliable aircraft"),
    ("kyoto", "kyoto.mp3", [], lambda ev: len(n_air(ev)) == 0,
     "1 h 49 city ambience -> no reliable aircraft"),
    ("gatwick", None, ["--temp", "12", "--start-clock", "05:46"],
     lambda ev: bool(near(ev, 15605.1, 3, ("reliable",))) and
                sum(bool(near(ev, t, 8)) for t in (14744.5, 15180.9, 15414.9)) >= 2,
     "ATR at 15605 s reliable; >= 2 of the 3 survey-aircraft passes reliable/usable"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(HERE, "videostests"))
    ap.add_argument("--gatwick", help="audio of the Gatwick stream (long: ~25 min)")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "regression"))
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    report = []
    for name, fname, extra, check, desc in CASES:
        if a.only and name not in a.only:
            continue
        path = a.gatwick if name == "gatwick" else os.path.join(a.dir, fname)
        if not path or not os.path.exists(path):
            report.append((name, "SKIP", "file not found", desc))
            continue
        cmd = [sys.executable, os.path.join(HERE, "scan.py"), path, "--out", a.out,
               "--no-overview"] + extra
        print(f"=== {name}: {' '.join(cmd[2:])}", flush=True)
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        stem = os.path.splitext(os.path.basename(path))[0]
        ev = json.load(open(os.path.join(a.out, f"{stem}_scan", "events.json")))["events"]
        ok = check(ev)
        summ = ", ".join(f"{e['event']} {e['status'][:3]} {e.get('t_cpa_heard_s', 0):.0f}s "
                         f"{e.get('speed_ms', 0):.0f}m/s {e.get('cpa_slant_m', 0):.0f}m"
                         for e in ev if e["status"] != "rejected")
        report.append((name, "PASS" if ok else "FAIL", summ or "(nothing kept)", desc))
        print(f"    {'PASS' if ok else 'FAIL'}: {summ or '(nothing kept)'}", flush=True)
    print("\n" + "\n".join(f"{n:8s} {r:4s}  {d}\n          -> {s}" for n, r, s, d in report))


if __name__ == "__main__":
    main()
