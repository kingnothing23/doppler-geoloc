#!/usr/bin/env python3
"""Evaluate stage 1 against a list of flights identified in the video.

    python eval_flights.py --flights videostests/heathrow_2026-10-18_flights.txt \
        --adsb adsb/heathrow_2026-10-18.csv.gz \
        --events results/heathrow_2026-10-18_scan/events.json \
        --date 2026-10-18 --airport 51.4700 -0.4543

1. finds each listed flight in the ADS-B data (callsign = ICAO airline
   prefix + flight number, e.g. BA54 -> BAW54)
2. calibrates the video clock: for each flight, the ADS-B time of
   touchdown (landing) / lift-off (departure) / lowest point (go-around)
   minus its time in the video gives an estimate of the video start time;
   the median is used, the spread tells how good the labels are
3. checks whether stage 1 found an event (reliable or usable) near each
   listed flight, and compares the measured speed with the ADS-B speed at
   the heard CPA time
"""
import argparse
import csv
import gzip
import json
import re
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np

IATA_TO_ICAO = {
    "VS": "VIR", "UA": "UAL", "BA": "BAW", "EY": "ETD", "AI": "AIC", "QR": "QTR",
    "SQ": "SIA", "FB": "LZB", "LO": "LOT", "AZ": "ITY", "LH": "DLH", "FI": "ICE",
    "DL": "DAL", "SV": "SVA", "EK": "UAE", "AH": "DAH", "AS": "ASA", "AF": "AFR",
    "KL": "KLM", "IB": "IBE", "EI": "EIN", "U2": "EZY", "FR": "RYR", "W6": "WZZ",
    "AA": "AAL", "AC": "ACA", "TK": "THY", "LX": "SWR", "OS": "AUA", "SK": "SAS",
    "AY": "FIN", "TP": "TAP", "GR": "AUR",
}


def hms(s):
    p = [int(x) for x in s.strip().split(":")]
    while len(p) < 3:
        p.insert(0, 0)
    return p[0] * 3600 + p[1] * 60 + p[2]


def fmt(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%H:%M:%S")


def load_flights(path):
    out = []
    for line in open(path, encoding="utf-8"):
        if not line.strip() or line.startswith("#"):
            continue
        parts = [x.strip() for x in line.split("|")]
        t, airline, flight, typ = parts[:4]
        note = parts[4] if len(parts) > 4 else ""
        kind = ("go-around" if "go around" in note else
                "departure" if ("departing" in note or note.startswith("to ")) else "landing")
        out.append(dict(t_video=hms(t), airline=airline, flight=flight, type=typ,
                        note=note, kind=kind))
    return out


def callsign_candidates(flight):
    m = re.match(r"([A-Z0-9]{2})(\d+)([A-Z]?)", flight)
    if not m:
        return set(), None
    pre = IATA_TO_ICAO.get(m.group(1))
    num = str(int(m.group(2)))
    return ({f"{pre}{num}", f"{pre}{num}{m.group(3)}"} if pre else set()), (pre, num)


def load_adsb(path):
    tr = defaultdict(list)
    with gzip.open(path, "rt") as fh:
        for r in csv.DictReader(fh):
            tr[r["icao24"]].append(r)
    out = {}
    for icao, rows in tr.items():
        rows.sort(key=lambda r: int(float(r["time"])))
        cs = {r["callsign"].strip() for r in rows if r["callsign"].strip()}
        out[icao] = dict(rows=rows, callsigns=cs)
    return out


def find_flight(adsb, fl):
    exact, (pre, num) = callsign_candidates(fl["flight"])
    hits = [i for i, a in adsb.items() if a["callsigns"] & exact]
    if not hits and pre:   # alphanumeric callsign: same prefix, same leading digits
        hits = [i for i, a in adsb.items()
                if any(c.startswith(pre) and re.sub(r"\D", "", c[3:]) == num for c in a["callsigns"])]
    return hits


def key_time(rows, kind):
    """touchdown / lift-off / lowest point (UTC s) from the ADS-B rows."""
    t = np.array([int(float(r["time"])) for r in rows])
    gnd = np.array([r["onground"].strip().lower() == "true" for r in rows])
    if kind == "landing":
        idx = np.where(~gnd[:-1] & gnd[1:])[0]
        return float(t[idx[-1] + 1]) if len(idx) else None
    if kind == "departure":
        idx = np.where(gnd[:-1] & ~gnd[1:])[0]
        return float(t[idx[0] + 1]) if len(idx) else None
    alt = np.array([float(r["geoaltitude"]) if r["geoaltitude"] else np.nan for r in rows])
    if np.all(np.isnan(alt)):
        return None
    return float(t[np.nanargmin(alt)])


def speed_at(rows, t_abs):
    t = np.array([int(float(r["time"])) for r in rows])
    v = np.array([float(r["velocity"]) if r["velocity"] else np.nan for r in rows])
    ok = np.isfinite(v)
    if ok.sum() < 2 or not (t[ok][0] <= t_abs <= t[ok][-1]):
        return None
    return float(np.interp(t_abs, t[ok], v[ok]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--flights", required=True)
    ap.add_argument("--adsb", required=True)
    ap.add_argument("--events", help="events.json from scan.py (step 3)")
    ap.add_argument("--date", required=True, help="YYYY-MM-DD (UTC day of the video)")
    ap.add_argument("--window", type=float, default=90, help="match window (s)")
    ap.add_argument("--out", help="write the per-flight table as JSON")
    a = ap.parse_args()

    flights = load_flights(a.flights)
    adsb = load_adsb(a.adsb)
    print(f"{len(flights)} listed flights, {len(adsb)} aircraft in ADS-B")

    # 1-2: find flights and calibrate the clock
    offs = []
    for fl in flights:
        hits = find_flight(adsb, fl)
        fl["icao24"] = hits[0] if len(hits) == 1 else (hits if hits else None)
        if len(hits) == 1:
            kt = key_time(adsb[hits[0]]["rows"], fl["kind"])
            fl["t_key_utc"] = kt
            if kt is not None:
                fl["start_est"] = kt - fl["t_video"]
                offs.append(fl["start_est"])
    found = sum(isinstance(f["icao24"], str) for f in flights)
    print(f"found in ADS-B: {found}/{len(flights)}")
    if not offs:
        raise SystemExit("no flight could be timed; check callsigns / time window")
    # robust: densest 120 s cluster of estimates (wrong callsign matches and
    # labels shared by two aircraft give far outliers), then its median
    o = np.sort(np.array(offs))
    counts = [np.sum((o >= x) & (o <= x + 120)) for x in o]
    x0 = o[int(np.argmax(counts))]
    cl = o[(o >= x0) & (o <= x0 + 120)]
    med = float(np.median(cl))
    mad = float(np.median(np.abs(cl - med)))
    print(f"video start (UTC): {fmt(med)} from a cluster of {len(cl)}/{len(offs)} timed flights "
          f"(median abs deviation {mad:.0f} s); outliers: {len(offs) - len(cl)}")
    for fl in flights:
        if "start_est" in fl:
            fl["dev_s"] = fl["start_est"] - med

    # 3: compare with stage-1 events
    if a.events:
        ev = [e for e in json.load(open(a.events))["events"]
              if e["status"] in ("reliable", "usable") and "t_cpa_heard_s" in e]
        n_det = 0
        errs = []
        print(f"\n{'video':>8} {'flight':8} {'kind':9} {'dev':>5}  detection")
        for fl in flights:
            line = f"{fl['t_video']//3600}:{fl['t_video']%3600//60:02d}:{fl['t_video']%60:02d}"
            dev = f"{fl.get('dev_s', float('nan')):+5.0f}"
            near = [e for e in ev if abs(e["t_cpa_heard_s"] - fl["t_video"]) <= a.window]
            if not near:
                print(f"{line:>8} {fl['flight']:8} {fl['kind']:9} {dev}  -- not detected")
                fl["detected"] = False
                continue
            n_det += 1
            e = min(near, key=lambda e: abs(e["t_cpa_heard_s"] - fl["t_video"]))
            fl["detected"] = True
            fl["event"] = e["event"]
            txt = (f"{e['event']} {e['status']} at {e['t_cpa_heard_s']:.0f}s "
                   f"({e['t_cpa_heard_s'] - fl['t_video']:+.0f}s): {e['speed_ms']:.1f} m/s, "
                   f"{e['cpa_slant_m']:.0f} m, {e['n_lines']} lines")
            if isinstance(fl["icao24"], str):
                v = speed_at(adsb[fl["icao24"]]["rows"], med + e["t_cpa_heard_s"])
                if v is not None:
                    txt += f"  | ADS-B {v:.1f} m/s ({100*(e['speed_ms']-v)/v:+.0f}%)"
                    fl["speed_adsb"] = v
                    fl["speed_meas"] = e["speed_ms"]
                    if e["status"] == "reliable":
                        errs.append(100 * (e["speed_ms"] - v) / v)
            print(f"{line:>8} {fl['flight']:8} {fl['kind']:9} {dev}  {txt}")
        print(f"\ndetected: {n_det}/{len(flights)} listed flights within ±{a.window:.0f} s")
        if errs:
            e = np.array(errs)
            print(f"speed error, reliable events matched to a listed flight (n={len(e)}): "
                  f"median {np.median(e):+.1f}%, median |err| {np.median(np.abs(e)):.1f}%")
    if a.out:
        json.dump({"video_start_utc": fmt(med), "video_start_unix": med, "flights": flights},
                  open(a.out, "w"), indent=2, default=str)


if __name__ == "__main__":
    main()
