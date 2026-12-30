#!/usr/bin/env python3
"""Download ADS-B state vectors from the OpenSky Trino database.

    pip install trino
    python fetch_adsb.py --start 2026-05-27T04:40Z --end 2026-05-27T09:40Z \
        --center 51.148 -0.190 --radius-km 30 --out adsb/gatwick_2026-05-27.csv.gz

Login: a browser window opens for the OpenSky website login (the same
"external authentication" the Trino CLI uses). No password is stored.
Username: your OpenSky username in lowercase (--user, or the OPENSKY_USER
environment variable).

Follows OpenSky's efficient-use rules
(https://opensky-network.org/data/trino):
  - every query filters on the `hour` partition column
  - ONE query per hour, run one after another (limit is 2 concurrent)
  - small bounding box, only the columns needed, positions <= 15 s old
  - refuses windows longer than --max-hours (default 12) without --force
Repeatedly ignoring these rules gets an account banned.
"""
import argparse
import csv
import gzip
import math
import os
import sys
import time
from datetime import datetime, timezone

COLS = ["time", "icao24", "callsign", "lat", "lon", "baroaltitude", "geoaltitude",
        "velocity", "heading", "vertrate", "onground", "lastposupdate"]


def parse_utc(s: str) -> int:
    s = s.strip().replace("Z", "+00:00")
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.timestamp())


def bbox(lat, lon, radius_km):
    dlat = radius_km / 111.2
    dlon = radius_km / (111.2 * math.cos(math.radians(lat)))
    return lat - dlat, lat + dlat, lon - dlon, lon + dlon


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True, help="UTC start, e.g. 2026-05-27T04:40Z")
    ap.add_argument("--end", required=True, help="UTC end")
    ap.add_argument("--center", type=float, nargs=2, metavar=("LAT", "LON"), required=True)
    ap.add_argument("--radius-km", type=float, default=30.0)
    ap.add_argument("--user", default=os.environ.get("OPENSKY_USER"),
                    help="OpenSky username (lowercase); default: $OPENSKY_USER")
    ap.add_argument("--out", required=True, help="output .csv or .csv.gz")
    ap.add_argument("--max-hours", type=int, default=12)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if not a.user:
        ap.error("give your OpenSky username with --user (or set OPENSKY_USER)")

    t0, t1 = parse_utc(a.start), parse_utc(a.end)
    if t1 <= t0:
        sys.exit("end must be after start")
    h0, h1 = t0 // 3600 * 3600, (t1 - 1) // 3600 * 3600
    hours = list(range(h0, h1 + 1, 3600))
    if len(hours) > a.max_hours and not a.force:
        sys.exit(f"{len(hours)} hourly partitions requested (> {a.max_hours}). "
                 "Split the job or pass --force; keep requests small.")
    la0, la1, lo0, lo1 = bbox(*a.center, a.radius_km)

    try:
        import trino
        from trino.auth import OAuth2Authentication
    except ImportError:
        sys.exit("pip install trino")
    conn = trino.dbapi.connect(
        host="trino.opensky-network.org", port=443, http_scheme="https",
        user=a.user.lower(), auth=OAuth2Authentication(),
        catalog="minio", schema="osky")
    cur = conn.cursor()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    opener = gzip.open if a.out.endswith(".gz") else open
    total = 0
    with opener(a.out, "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(COLS)
        for i, h in enumerate(hours, 1):
            lo_t, hi_t = max(t0, h), min(t1, h + 3600)
            q = f"""
                SELECT {", ".join(COLS)}
                FROM state_vectors_data4
                WHERE hour = {h}
                  AND time BETWEEN {lo_t} AND {hi_t}
                  AND lat BETWEEN {la0:.5f} AND {la1:.5f}
                  AND lon BETWEEN {lo0:.5f} AND {lo1:.5f}
                  AND lat IS NOT NULL
                  AND time - lastposupdate <= 15
            """
            label = datetime.fromtimestamp(h, timezone.utc).strftime("%Y-%m-%d %H:00 UTC")
            tic = time.time()
            print(f"[{i}/{len(hours)}] {label} ...", end=" ", flush=True)
            cur.execute(q)
            rows = cur.fetchall()
            for r in rows:
                w.writerow(r)
            total += len(rows)
            print(f"{len(rows)} rows in {time.time()-tic:.0f} s")
            time.sleep(2)   # be gentle: strictly sequential, small pause
    print(f"done: {total} state vectors -> {a.out}")


if __name__ == "__main__":
    main()
