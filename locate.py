#!/usr/bin/env python3
"""Stage 2: find where a recording was made from its measured flyovers.

    python locate.py --events results/clip_scan/events.json \
        --adsb adsb/area.csv.gz --clip-start-utc 2026-05-27T04:46:00Z \
        --center 51.148 -0.190 --radius-km 8 --ground-m 60 --geoid-m 46 \
        --dt-window 90 --out results/locate_clip

Inputs
  events.json      from scan.py (uses the measured track points of each
                   event; default: every reliable aircraft-like event plus
                   every "usable" one, or pick with --event E34 --event E35)
  ADS-B csv(.gz)   from fetch_adsb.py, covering the area and time
  clip start       UTC time of clip second 0; --dt-window is how wrong it
                   may be (searched, shared by all events)
Outputs (in --out)
  result.json      best location, clock offset, matched aircraft per event
  map.html         interactive map (open in a browser; tiles from OSM)
  score.png        score map with aircraft tracks

Reading the result: one flyover gives a band along the aircraft's path
(and its mirror image on the other side of the path); two or more flyovers
from different directions pin down a point.
"""
import argparse
import json
import os
import time

import numpy as np

from doppler_geo.geo import EventData, Frame, candidates_for_event, coarse_to_fine, load_adsb
from doppler_geo.physics import speed_of_sound


def parse_utc(s):
    from datetime import datetime, timezone
    dt = datetime.fromisoformat(s.strip().replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def fmt_utc(t):
    from datetime import datetime, timezone
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def load_events(path, names):
    d = json.load(open(path))
    out = []
    for e in d["events"]:
        if names and e["event"] not in names:
            continue
        if not names:
            st = e.get("status") or ("reliable" if e.get("reliable") else "rejected")
            ok = (st == "reliable" and e.get("kind") == "aircraft-like") or st == "usable"
            if not ok:
                continue
        if "tracks" not in e:
            raise SystemExit(f"{e['event']} has no track points: re-run scan.py "
                             "(newer version saves them)")
        trs = []
        for tr in e["tracks"]:
            t = np.array(tr["t"], float)
            f = np.array(tr["f"], float)
            w = 10 ** (np.clip(np.array(tr.get("snr_db", [10] * len(t)), float), 0, 30) / 20)
            trs.append((t, f, w / w.mean()))
        out.append(EventData(e["event"], trs, float(e.get("t_cpa_heard_s", np.mean(trs[0][0])))))
    return out


def write_map(path, frame, res, trajs, used, best_ll, events_info, title):
    """Leaflet page: consistent cells coloured by score, aircraft tracks."""
    S = res.score
    finite = np.isfinite(S)
    smin = float(S[finite].min())
    thr = 1.5 * smin + 0.15
    X, Y = np.meshgrid(res.xs, res.ys)
    sel = finite & (S <= max(thr, np.percentile(S[finite], 3)))
    lat, lon = frame.to_ll(X[sel], Y[sel])
    sc = S[sel]
    order = np.argsort(sc)[:4000]
    cell = float(res.xs[1] - res.xs[0])
    pts = [[round(float(lat[i]), 6), round(float(lon[i]), 6),
            round(float((sc[i] - smin) / max(thr - smin, 1e-6)), 3)] for i in order]
    lines = []
    for a in used:
        tj = trajs[a]
        la, lo = frame.to_ll(tj.p[::5, 0], tj.p[::5, 1])
        lines.append({"name": f"{tj.callsign or tj.icao24} ({tj.icao24})",
                      "pts": [[round(float(x), 6), round(float(y), 6)] for x, y in zip(la, lo)]})
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{title}</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#m{{height:100%;margin:0}} .info{{background:#fff;padding:8px 10px;font:13px sans-serif;border-radius:4px;box-shadow:0 0 6px #0003;max-width:360px}}</style>
</head><body><div id="m"></div><script>
const P={json.dumps(pts)}, L_={json.dumps(lines)}, B={json.dumps([round(best_ll[0], 6), round(best_ll[1], 6)])};
const m=L.map('m').setView(B,14);
// OSM's own tile servers refuse pages opened from a local file; use CARTO + Esri
const plan=L.tileLayer('https://{{s}}.basemaps.cartocdn.com/rastertiles/voyager/{{z}}/{{x}}/{{y}}.png',{{maxZoom:20,subdomains:'abcd',attribution:'&copy; OpenStreetMap contributors &copy; CARTO'}});
const sat=L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}',{{maxZoom:19,attribution:'Imagery &copy; Esri, Maxar, Earthstar Geographics'}});
sat.addTo(m); L.control.layers({{'Satellite (Esri)':sat,'Plan (CARTO)':plan}}).addTo(m);
const half={cell / 2:.1f};
function col(q){{const r=Math.round(255*Math.min(1,q*1.2)), g=Math.round(200*(1-q)); return `rgb(${{r}},${{g}},40)`;}}
for(const [la,lo,q] of P){{const dlat=half/111320, dlon=half/(111320*Math.cos(la*Math.PI/180));
 L.rectangle([[la-dlat,lo-dlon],[la+dlat,lo+dlon]],{{stroke:false,fillColor:col(q),fillOpacity:0.55}}).addTo(m);}}
const pal=['#1f77b4','#9467bd','#17becf','#e377c2','#8c564b'];
L_.forEach((l,i)=>L.polyline(l.pts,{{color:pal[i%pal.length],weight:3}}).bindTooltip(l.name).addTo(m));
L.marker(B).bindPopup('best score').addTo(m);
const info=L.control({{position:'topright'}}); info.onAdd=()=>{{const d=L.DomUtil.create('div','info');
d.innerHTML={json.dumps(events_info)}; return d;}}; info.addTo(m);
</script></body></html>"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)


def plot_png(path, frame, coarse, fine, trajs, used, best_xy):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(16, 7.5))
    for ax, res, ttl in ((axs[0], coarse, "coarse"), (axs[1], fine, "refined")):
        if res is None:
            continue
        S = np.where(np.isfinite(res.score), res.score, np.nan)
        smin = np.nanmin(S)
        im = ax.pcolormesh(res.xs / 1000, res.ys / 1000, S, shading="auto", cmap="viridis_r",
                           vmin=smin, vmax=min(np.nanpercentile(S, 60), 3 * smin + 1))
        fig.colorbar(im, ax=ax, label="summed robust residual (Hz), lower = better")
        for a in used:
            tj = trajs[a]
            ax.plot(tj.p[:, 0] / 1000, tj.p[:, 1] / 1000, "-", color="red", lw=1)
            ax.annotate(tj.callsign or tj.icao24, (tj.p[-1, 0] / 1000, tj.p[-1, 1] / 1000),
                        color="red", fontsize=8)
        ax.plot(best_xy[0] / 1000, best_xy[1] / 1000, "w*", ms=14, mec="k")
        ax.set_xlim(res.xs[0] / 1000, res.xs[-1] / 1000)
        ax.set_ylim(res.ys[0] / 1000, res.ys[-1] / 1000)
        ax.set_aspect("equal")
        ax.set_xlabel("east (km from centre)")
        ax.set_ylabel("north (km)")
        ax.set_title(ttl)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", required=True)
    ap.add_argument("--event", action="append", help="event id(s) to use, e.g. E34")
    ap.add_argument("--adsb", required=True)
    ap.add_argument("--clip-start-utc", required=True)
    ap.add_argument("--dt-window", type=float, default=5.0,
                    help="how far off the clip start time may be (s), searched")
    ap.add_argument("--center", type=float, nargs=2, metavar=("LAT", "LON"), required=True)
    ap.add_argument("--radius-km", type=float, default=8.0)
    ap.add_argument("--grid-m", type=float, default=250.0)
    ap.add_argument("--fine-m", type=float, default=25.0)
    ap.add_argument("--ground-m", type=float, default=50.0,
                    help="ground elevation AMSL (m) of the search area (DEM: to do)")
    ap.add_argument("--geoid-m", type=float, default=47.0,
                    help="geoid undulation N (m): ~46 SE England, ~48-50 France/Belgium")
    ap.add_argument("--temp", type=float, default=15.0)
    ap.add_argument("--max-range-km", type=float, default=15.0,
                    help="only aircraft that came this close to the area are tested")
    ap.add_argument("--out", default="results/locate")
    a = ap.parse_args()

    tic = time.time()
    os.makedirs(a.out, exist_ok=True)
    c = speed_of_sound(a.temp)
    clip0 = parse_utc(a.clip_start_utc)
    events = load_events(a.events, a.event)
    if not events:
        raise SystemExit("no events selected")
    t_lo = clip0 + min(min(t[0] for t, _, _ in e.tracks) for e in events) - a.dt_window - 600
    t_hi = clip0 + max(max(t[-1] for t, _, _ in e.tracks) for e in events) + a.dt_window + 600
    frame = Frame(*a.center)
    print(f"loading ADS-B {a.adsb} for {fmt_utc(t_lo)} .. {fmt_utc(t_hi)} ...")
    trajs = load_adsb(a.adsb, frame, a.geoid_m, t_range=(t_lo, t_hi))
    print(f"  {len(trajs)} aircraft trajectories")
    cand = [candidates_for_event(trajs, e, clip0 + e.t_cpa_clip, (0.0, 0.0),
                                 a.radius_km * 1000 + a.max_range_km * 1000, a.dt_window)
            for e in events]
    for e, cl in zip(events, cand):
        print(f"  {e.name}: heard CPA at clip {e.t_cpa_clip:.1f} s = {fmt_utc(clip0 + e.t_cpa_clip)};"
              f" {len(cl)} candidate aircraft")
    r = a.radius_km * 1000
    xs = np.arange(-r, r + 1e-6, a.grid_m)
    ys = np.arange(-r, r + 1e-6, a.grid_m)
    dstep = 2.0 if a.dt_window > 10 else 0.5
    dts = np.arange(-a.dt_window, a.dt_window + 1e-9, dstep)
    print(f"search: {len(xs)}x{len(ys)} cells at {a.grid_m:.0f} m, clock offsets "
          f"{-a.dt_window:+.0f}..{a.dt_window:+.0f} s in {dstep} s steps")
    coarse, fine = coarse_to_fine(trajs, events, clip0, xs, ys, a.ground_m, c, dts,
                                  cand=cand, fine_m=a.fine_m)
    res = fine if fine is not None else coarse
    S = res.score
    j = np.unravel_index(np.nanargmin(np.where(np.isfinite(S), S, np.nan)), S.shape)
    bx, by = res.xs[j[1]], res.ys[j[0]]
    blat, blon = frame.to_ll(bx, by)
    smin = float(S[j])
    consistent = np.isfinite(S) & (S <= 1.5 * smin + 0.15)
    cell = float(res.xs[1] - res.xs[0])
    X, Y = np.meshgrid(res.xs, res.ys)
    used = sorted({int(ac[j]) for ac in res.best_ac if ac[j] >= 0})
    matched = []
    for e, ac in zip(events, res.best_ac):
        tj = trajs[int(ac[j])] if ac[j] >= 0 else None
        matched.append({"event": e.name,
                        "aircraft": None if tj is None else (tj.callsign or tj.icao24),
                        "icao24": None if tj is None else tj.icao24})
    out = {
        "best": {"lat": float(blat), "lon": float(blon), "score_hz": smin,
                 "clock_offset_s": float(res.best_dt[j]),
                 "clip_start_utc_corrected": fmt_utc(clip0 + float(res.best_dt[j]))},
        "consistent_area_km2": float(consistent.sum() * cell * cell / 1e6),
        "consistent_extent_m": [float(np.ptp(X[consistent])), float(np.ptp(Y[consistent]))],
        "matched": matched,
        "settings": vars(a),
    }
    with open(os.path.join(a.out, "result.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    info = (f"<b>best</b> {blat:.5f}, {blon:.5f}<br>clock offset {res.best_dt[j]:+.2f} s<br>"
            f"residual {smin:.2f} Hz<br>consistent area {out['consistent_area_km2']:.2f} km&sup2;<br>"
            + "<br>".join(f"{m['event']}: {m['aircraft']}" for m in matched))
    write_map(os.path.join(a.out, "map.html"), frame, res, trajs, used, (blat, blon), info,
              "doppler-geoloc result")
    plot_png(os.path.join(a.out, "score.png"), frame, coarse, fine, trajs, used, (bx, by))
    print(f"\nbest: {blat:.5f}, {blon:.5f}   residual {smin:.2f} Hz   "
          f"clock offset {res.best_dt[j]:+.2f} s")
    print(f"consistent area: {out['consistent_area_km2']:.3f} km2 "
          f"({out['consistent_extent_m'][0]:.0f} x {out['consistent_extent_m'][1]:.0f} m)")
    for m in matched:
        print(f"  {m['event']} matched to {m['aircraft']} ({m['icao24']})")
    print(f"-> {a.out}  ({time.time()-tic:.0f} s)")


if __name__ == "__main__":
    main()
