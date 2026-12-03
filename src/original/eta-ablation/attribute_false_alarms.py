"""False-alarm attribution: for every ALERT on a negative window (and wrong-pair ALERT on a positive window), classify the selected pair
by true root type at the window time (both real / one real one complex / both complex = already collided), by time since the last
collision, by sign of observed tau_iso, and by active period vs quiet tail. Same systems, noise and seeds as the phase-2 test cells
(replication verified against per_system_counts.csv). Detectors A and B(eta_max 0.2), bands [0.5,1.5] (calibrated) and [0.1,2.0].
Run: python3 -I attribute_false_alarms.py
"""
import csv, os, sys, zlib, importlib.util
import numpy as np
from multiprocessing import Pool
D = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0]]
sp = importlib.util.spec_from_file_location("eta_ablation", os.path.join(D, "eta_ablation.py"))
ea = importlib.util.module_from_spec(sp); sys.modules["eta_ablation"] = ea; sp.loader.exec_module(ea)
bd = ea.bd; DT, DELTA = ea.DT, ea.DELTA
BANDS = [(0.5, 1.5), (0.1, 2.0)]; DETS = [("A", 0.0), ("B", 0.2)]
CELLS = [(s, N, g) for s in ("B", "C") for N in (4, 6, 8) for g in (0.001, 0.01, 0.05)]

def timebin(ds):
    if ds is None: return "no collision yet"
    return "0-0.04 after" if ds < 0.04 else ("0.04-0.12 after" if ds < 0.12 else ">0.12 after")

def run(cell):
    scn, N, sigma = cell
    rng = np.random.default_rng(np.random.SeedSequence([ea.SEED2, 2, zlib.crc32(scn.encode()), N, int(sigma*1e4), 0]))
    rows = []; tot = {}
    for si in range(12):
        S = bd.System(scn, N, rng)
        evt = [e[0] for e in S.ev]
        for tr in range(8):
            for t in S.ts:
                k = round(t/ea.DT); zt, nr = S.states[k]; zpt, _ = S.states[k - round(DELTA/DT)]
                lab, tau, pairs = S.label(t)
                if lab == "amb": continue
                kn = np.arange(len(zt)); kp = np.arange(len(zpt))
                rng.random(len(zt)); rng.random(len(zpt))
                zn = zt + sigma*(rng.standard_normal(len(zt)) + 1j*rng.standard_normal(len(zt)))
                zp = zpt + sigma*(rng.standard_normal(len(zpt)) + 1j*rng.standard_normal(len(zpt)))
                F = ea.features(zn, zp, sigma)
                prev = [te for te in evt if te < t]; ds = (t - prev[-1]) if prev else None
                tail = not any(te > t for te in evt)
                for b in BANDS:
                    base = dict(gmin=2, band=b)
                    for v, e in DETS:
                        out, pr, te_, fb = ea.decide(F, base, v, e)
                        key = (scn, N, sigma, f"{b[0]}-{b[1]}", v)
                        c = tot.setdefault(key, [0, 0, 0, 0])
                        if lab == "neg": c[0] += 1; c[1] += out == 2
                        else: c[2] += 1
                        if out != 2: continue
                        a_, b_ = int(pr[0]), int(pr[1])
                        m = [i for i in range(len(F["iu"])) if F["iu"][i] == a_ and F["ju"][i] == b_][0]
                        nre = (a_ < nr) + (b_ < nr)
                        cls = {2: "both real", 1: "mixed", 0: "both complex (collided)"}[nre]
                        if lab == "neg": kind = "FA"
                        elif (min(a_, b_), max(a_, b_)) in pairs: continue
                        else: kind = "wrong pair (pos)"
                        rows.append((scn, N, sigma, f"{b[0]}-{b[1]}", v, kind, cls, timebin(ds), "tail" if tail else "active",
                                     "neg" if F["tau_iso"][m] < 0 else "pos", si, tr, round(t, 4)))
    return rows, tot

if __name__ == "__main__":
    with Pool(2) as p: res = p.map(run, CELLS)
    rows = [r for o in res for r in o[0]]
    with open(os.path.join(D, "false_alarm_attribution_windows.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scenario", "N", "sigma", "band", "detector", "kind", "pair_type", "since_last_collision", "period", "obs_tau_iso_sign", "system", "trial", "t"]); w.writerows(rows)
    # replication check against per_system_counts.csv
    import pandas as pd
    ps = pd.read_csv(os.path.join(D, "per_system_counts.csv"))
    ok = True
    for o in res:
        for key, c in o[1].items():
            scn, N, sg, band, v = key
            if band != "0.5-1.5": continue
            q = ps[(ps.scenario == scn) & (ps.N == N) & (ps.sigma == sg) & (ps.p_miss == 0) & (ps.config == v) & ((ps.eta_max == 0.2) | (ps.eta_max.isna()))]
            if int(q.neg_fa.sum()) != c[1]: ok = False; print("MISMATCH", key, int(q.neg_fa.sum()), c[1])
    print("replication vs per_system_counts (calibrated band):", "OK" if ok else "FAILED")
    d = pd.DataFrame(rows, columns=["scenario", "N", "sigma", "band", "detector", "kind", "pair_type", "since", "period", "sign", "system", "trial", "t"])
    d.to_pickle("/tmp/attr.pkl")
