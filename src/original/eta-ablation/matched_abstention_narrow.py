"""Matched-abstention comparison of detector A (tightened) vs B (calibrated).
Abstention = output UNCERTAIN (candidate exists, none good). Same systems/noise/seeds as phase-2 test cells.
Per (scenario, N, sigma, config, system): counts of pos/neg windows, hits, false alarms, wrong-pair, UNCERTAIN, ALERT.
Run: python3 -I matched_abstention.py
"""
import csv, os, sys, zlib, importlib.util
import numpy as np
from multiprocessing import Pool
D = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0]]
sp = importlib.util.spec_from_file_location("eta_ablation", os.path.join(D, "eta_ablation.py"))
ea = importlib.util.module_from_spec(sp); sys.modules["eta_ablation"] = ea; sp.loader.exec_module(ea)
bd = ea.bd; DT, DELTA = ea.DT, ea.DELTA
BANDS = [(0.7, 1.3), (0.8, 1.2), (0.9, 1.1), (0.95, 1.05), (0.98, 1.02)]; GMIN = [2]
CONFIGS = [("B", 2, (0.5, 1.5), 0.2)] + [("A", g, b, 0.0) for b in BANDS for g in GMIN]
CELLS = [(s, N, g) for s in ("B", "C") for N in (4, 6, 8) for g in (0.001,)]

def run(cell):
    scn, N, sigma = cell
    rng = np.random.default_rng(np.random.SeedSequence([ea.SEED2, 2, zlib.crc32(scn.encode()), N, int(sigma*1e4), 0]))
    out = []
    for si in range(12):
        S = bd.System(scn, N, rng)
        C = np.zeros((len(CONFIGS), 8))  # npos nneg hit FA wrong UNC ALERT n
        for tr in range(8):
            for t in S.ts:
                k = round(t/DT); zt, nr = S.states[k]; zpt, _ = S.states[k - round(DELTA/DT)]
                lab, tau, pairs = S.label(t)
                if lab == "amb": continue
                rng.random(len(zt)); rng.random(len(zpt))
                zn = zt + sigma*(rng.standard_normal(len(zt)) + 1j*rng.standard_normal(len(zt)))
                zp = zpt + sigma*(rng.standard_normal(len(zpt)) + 1j*rng.standard_normal(len(zpt)))
                F = ea.features(zn, zp, sigma)
                for ci, (v, g, b, e) in enumerate(CONFIGS):
                    o, pr, te_, fb = ea.decide(F, dict(gmin=g, band=b), v, e)
                    c = C[ci]; c[7] += 1; c[0] += lab == "pos"; c[1] += lab == "neg"
                    c[5] += o == 1; c[6] += o == 2
                    if o == 2:
                        if lab == "neg": c[3] += 1
                        elif (min(int(pr[0]), int(pr[1])), max(int(pr[0]), int(pr[1]))) in pairs: c[2] += 1
                        else: c[4] += 1
        for ci, (v, g, b, e) in enumerate(CONFIGS):
            out.append((scn, N, sigma, v, g, f"{b[0]}-{b[1]}", e, si, *C[ci].astype(int)))
    return out

if __name__ == "__main__":
    with Pool(2) as p: res = p.map(run, CELLS)
    with open(os.path.join(D, "matched_abstention_narrow_band_s0.001.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["scenario", "N", "sigma", "detector", "gmin", "band", "eta_max", "system", "n_pos", "n_neg", "hit", "false_alarm", "wrong_pair", "uncertain", "alert", "n_windows"])
        for o in res: w.writerows(o)
    print("done")
