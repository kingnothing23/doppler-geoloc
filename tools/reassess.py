"""Recompute the confidence verdict of a finished mf_locate run from its saved
zmax.npy, f0.npy and passes.json (no new search).
    python tools/reassess.py OUT_DIR RADIUS_M GRID_M"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from doppler_geo import aircraft_db
from doppler_geo.confidence import assess

out, radius, step = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
xs = np.arange(-radius, radius + 1e-6, step)
X, Y = np.meshgrid(xs, xs)
R = np.stack([X.ravel(), Y.ravel()], -1)
z = np.load(os.path.join(out, "zmax.npy"))
f0 = np.load(os.path.join(out, "f0.npy")) if os.path.exists(os.path.join(out, "f0.npy")) else None
ps = json.load(open(os.path.join(out, "passes.json")))
ids = [p["icao24"] for p in ps]
cl = [aircraft_db.classify(i) for i in ids]
w = np.array([aircraft_db.CLASS_WEIGHT[c] for _, c in cl])
r = assess(z, R, ids, w, f0=f0, types=[t or i for (t, _), i in zip(cl, ids)],
           tonal=[c in aircraft_db.TONAL for _, c in cl])
print(f"{os.path.basename(out):14s} witnesses {r['n_witnesses']:2d} (consistent {r['n_consistent']:2d})  "
      f"tonal witness {r['tonal_witness']}  edge {r['clock_at_edge']}  loo {r['loo_max_shift_m']:.0f} m  "
      f"-> {'LOCATED' if r['located'] else 'no answer: ' + r['reason']}")
