"""Does a coupling gate add anything beyond tuning the distance+speed thresholds?  Same observations as the ablation test phase (same seeds, same RNG order).
Configs: A over an extended base-threshold grid (24 points; the distance+speed frontier), B(eta gate) and R(|Re q| gate) at the primary base thresholds.
Run: python3 -I frontier.py"""
import csv, importlib.util, json, os, time, zlib
import numpy as np
from multiprocessing import Pool
OUT = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location("ab", os.path.join(OUT, "eta_ablation.py")); ab = importlib.util.module_from_spec(sp); sp.loader.exec_module(ab)
bd = ab.bd; TW, DT, DELTA = ab.TW, ab.DT, ab.DELTA
CAL = json.load(open(os.path.join(OUT, "calibration.json"))); BASE = dict(gmin=CAL["base"]["gmin"], band=tuple(CAL["base"]["band"]))
A_GRID = [dict(gmin=g, band=b) for g in (2, 3, 5, 8, 12, 20) for b in ((0.5, 1.5), (0.3, 2.0), (0.7, 1.3), (0.85, 1.15))]
EGX = (0.05, 0.1, 0.2, 0.3, 0.5, 1.0)
CFG = [("A", i, None) for i in range(len(A_GRID))] + [("B", None, e) for e in EGX] + [("R", None, e) for e in EGX]
def dec(F, c):
    v, i, e = c
    if v == "A": return ab.decide(F, A_GRID[i], "A", 0)[:2]
    if v == "B": return ab.decide(F, BASE, "B", e)[:2]
    G = dict(F); G["eta"] = np.abs(F["q"].real); return ab.decide(G, BASE, "B", e)[:2]
def task(t):
    scn, N, sigma, nsys, ntr = t; pmiss = 0.0
    rng = np.random.default_rng(np.random.SeedSequence([ab.SEED2, 2, zlib.crc32(scn.encode()), N, int(sigma*1e4), int(pmiss*100)]))
    res = []
    for si in range(nsys):
        S = bd.System(scn, N, rng); cnt = np.zeros((len(CFG), 8)); n_pos = n_neg = 0
        for tr in range(ntr):
            for t_ in S.ts:
                k = round(t_/DT); zt, _ = S.states[k]; zpt, _ = S.states[k - round(DELTA/DT)]
                lab, tau, pairs = S.label(t_)
                if lab == "amb": continue
                kn = np.where(rng.random(len(zt)) >= pmiss)[0]; kp = np.where(rng.random(len(zpt)) >= pmiss)[0]
                zn = zt[kn] + sigma*(rng.standard_normal(len(kn)) + 1j*rng.standard_normal(len(kn)))
                zp = zpt[kp] + sigma*(rng.standard_normal(len(kp)) + 1j*rng.standard_normal(len(kp)))
                n_pos += lab == "pos"; n_neg += lab == "neg"
                F = ab.features(zn, zp, sigma) if len(zn) >= 2 else None
                if F is not None:
                    ti, tj = kn[F["iu"]], kn[F["ju"]]
                    isc = np.array([(min(a, b), max(a, b)) in pairs for a, b in zip(ti, tj)]) if lab == "pos" else None
                for ci, c in enumerate(CFG):
                    if F is None: out, pr = 1, None
                    else: out, pr = dec(F, c)
                    pok = -1
                    if out == 2 and lab == "pos": pok = int(isc[(F["iu"] == pr[0]) & (F["ju"] == pr[1])][0])
                    if lab == "pos":
                        cnt[ci, 0] += out == 2 and pok == 1; cnt[ci, 1] += out == 2 and pok == 0; cnt[ci, 3] += out == 1
                    else: cnt[ci, 4] += out == 2; cnt[ci, 5] += out == 1
        res.append((scn, N, sigma, si, n_pos, n_neg, cnt))
    return res
if __name__ == "__main__":
    t0 = time.time()
    combos = [("A", 2)] + [("B", n) for n in (4, 6, 8)] + [("C", n) for n in (4, 6, 8)] + [("D", n) for n in (2, 4, 6, 8)] + [("E1", n) for n in (2, 4, 6, 8)] + [("E2", n) for n in (2, 4, 6, 8)]
    T = [(s, N, g, 12, 8) for s, N in combos for g in (1e-3, 1e-2)]
    with Pool(2) as p: out = [r for o in p.map(task, T) for r in o]
    with open(os.path.join(OUT, "frontier_per_system.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["scenario", "N", "sigma", "system", "n_pos", "n_neg", "config", "gmin", "band_lo", "band_hi", "eta_max", "pos_hit", "pos_wrong", "pos_unc", "neg_fa", "neg_unc"])
        for scn, N, sg, si, npos, nneg, cnt in out:
            for ci, (v, i, e) in enumerate(CFG):
                b = A_GRID[i] if v == "A" else BASE
                w.writerow([scn, N, sg, si, npos, nneg, v, b["gmin"], b["band"][0], b["band"][1], "" if e is None else e, int(cnt[ci, 0]), int(cnt[ci, 1]), int(cnt[ci, 3]), int(cnt[ci, 4]), int(cnt[ci, 5])])
    print("done %.0fs" % (time.time() - t0))
