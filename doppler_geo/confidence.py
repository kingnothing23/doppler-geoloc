"""Confidence of a matched-filter localisation, from the per-pass z values.

The total score alone is a poor judge: with many passes and a big search grid,
noise alone reaches high totals (look-elsewhere effect), and a shifted-clock
control can be as high as a correct answer. colsto's video asked instead for
two different aircraft that agree on one place ("two-event lock"). Same here:

  contributing aircraft   distinct aircraft (icao24) with z > z0 at the answer
  consistent aircraft     contributing aircraft whose OWN best place (alone,
                          same clock) lies within `agree_m` of the answer:
                          each one points there independently
  leave-one-out shift     largest move of the answer when the evidence of any
                          one aircraft is removed

Verdict "located" when >= 2 consistent aircraft AND the answer moves less than
`agree_m` when any single aircraft is removed.

Two safeguards, added after a false positive on Heathrow 18/10 (12 h of jets,
fixed hum at ~288/576 Hz, every arrival on the same path):
  - clock at the edge of the searched window -> no answer (the optimum is
    outside the prior uncertainty, or the score is driven by something else)
  - aircraft of DIFFERENT types whose best frequency is the same (within 2 %,
    or a x2 / x3 multiple) are one witness, not several: a stationary tone in
    the recording, not their engines
  - at least one witness must be a propeller aircraft or a helicopter with
    clear evidence (contribution >= min_tonal_contrib): jets give weak, mostly
    broadband lines, and agreement among jets alone was the Heathrow trap
    (same approach path for every arrival, same hum)
"""
import numpy as np


def contributions(zmax, weights, z0=5.0):
    return np.clip(zmax.astype(np.float32) - z0, 0, None) * weights[None, None, :]


def _same_tone(fa, fb, tol=0.02):
    r = max(fa, fb) / max(min(fa, fb), 1e-6)
    return any(abs(np.log(r / m)) < tol for m in (1.0, 2.0, 3.0, 1.5))


def assess(zmax, R, ac_ids, weights=None, z0=5.0, agree_m=1000.0, f0=None, types=None,
           tonal=None, min_tonal_contrib=2.0):
    """zmax (k, n_dt, n_pass); R (k, >=2) candidate xy; ac_ids: aircraft id
    per pass (passes of the same aircraft are grouped)."""
    P = zmax.shape[2]
    w = np.ones(P) if weights is None else np.asarray(weights, float)
    C = contributions(zmax, w, z0)
    S = C.sum(2)
    k, d = np.unravel_index(np.argmax(S), S.shape)
    ids = np.asarray(ac_ids)
    uniq = [a for a in dict.fromkeys(ids)]
    groups = {a: np.where(ids == a)[0] for a in uniq}
    per = []
    for a, idx in groups.items():
        ca = C[:, :, idx].sum(2)                # this aircraft alone
        if ca[k, d] <= 0:
            continue
        ka = int(np.argmax(ca[:, d]))           # its own best place, same clock
        dist_own = float(np.hypot(*(R[ka, :2] - R[k, :2])))
        rest = S - ca                           # everything except it
        kr, dr = np.unravel_index(np.argmax(rest), rest.shape)
        shift = float(np.hypot(*(R[kr, :2] - R[k, :2])))
        fbest = None
        if f0 is not None:
            pbest = idx[int(np.argmax(C[k, d, idx]))]
            fbest = float(f0[k, d, pbest])
        per.append({"id": a, "f0": fbest, "type": (types[idx[0]] if types is not None else None),
                    "tonal": (bool(tonal[idx[0]]) if tonal is not None else True),
                    "contrib": float(ca[k, d]), "own_best_m": dist_own,
                    "consistent": dist_own <= agree_m, "loo_shift_m": shift,
                    "share": 0.0})
    tot = sum(p["contrib"] for p in per) or 1.0
    for p in per:
        p["share"] = p["contrib"] / tot
    per.sort(key=lambda p: -p["contrib"])
    # independent witnesses: consistent aircraft, merging different types that
    # share one tone (hum in the recording)
    cons = [p for p in per if p["consistent"]]
    groups = []
    for p in cons:
        for g in groups:
            if any(p["f0"] is not None and q["f0"] is not None and q["type"] != p["type"]
                   and _same_tone(p["f0"], q["f0"]) for q in g):
                g.append(p); break
        else:
            groups.append([p])
    n_cons = len(cons)
    n_wit = len(groups)
    loo = max([p["loo_shift_m"] for p in per], default=np.inf)
    n_dt = zmax.shape[1]
    edge = n_dt > 2 and d in (0, n_dt - 1)
    tonal_ok = any(p["tonal"] and p["contrib"] >= min_tonal_contrib for p in cons)
    located = n_wit >= 2 and loo <= agree_m and not edge and tonal_ok
    reason = ("clock at the edge of the search window" if edge else
              "no propeller/helicopter with clear evidence among the witnesses (jets only)" if not tonal_ok else
              "fewer than 2 independent aircraft agree" if n_wit < 2 else
              "answer moves when one aircraft is removed" if loo > agree_m else "")
    return {"k": int(k), "d": int(d), "score": float(S[k, d]), "n_contrib": len(per),
            "n_consistent": int(n_cons), "n_witnesses": int(n_wit), "clock_at_edge": bool(edge), "tonal_witness": bool(tonal_ok),
            "reason": reason, "loo_max_shift_m": loo,
            "top_share": per[0]["share"] if per else 1.0,
            "located": bool(located), "aircraft": per}
