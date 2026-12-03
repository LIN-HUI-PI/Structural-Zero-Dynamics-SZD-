"""R4-F: closing-rate band sensitivity. Same systems, noise, missing roots, seeds (cell seeds do not depend on thresholds);
only the closing band changes. Imports eta_ablation (unmodified). gmin=2, eta_max=0.2 fixed.
Run: python3 -I band_sensitivity.py
"""
import csv, os, sys, time
import numpy as np
from multiprocessing import Pool
sys.argv = [sys.argv[0]]
import importlib.util
_sp = importlib.util.spec_from_file_location('eta_ablation', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eta_ablation.py'))
ea = importlib.util.module_from_spec(_sp); sys.modules['eta_ablation'] = ea; _sp.loader.exec_module(ea)
OUT = ea.OUT
BANDS = [(0.5, 1.5), (0.1, 2.0), (0.3, 2.0), (0.7, 1.3)]
SIGMAS = (0.01, 0.05)
CI = {c: i for i, c in enumerate(ea.CONFIGS)}
IDX = {"A": CI[("A", None)], "B": CI[("B", 0.2)], "C": CI[("C", None)], "D": CI[("D", 0.2)]}

def cells(band):
    base = dict(gmin=2, band=band)
    T = [t for t in ea.tasks_for(2, base, 0.2, 12, 8) if t[3] in SIGMAS]
    return T

def boot(num, den, rng, B=2000):
    num, den = np.asarray(num, float), np.asarray(den, float); n = len(num)
    if den.sum() == 0: return np.nan, np.nan, np.nan
    pt = num.sum() / den.sum(); bs = []
    for _ in range(B):
        i = rng.integers(0, n, n); d = den[i].sum(); bs.append(num[i].sum() / d if d > 0 else np.nan)
    return pt, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)

if __name__ == "__main__":
    t0 = time.time(); rows = []; rng = np.random.default_rng(20261129)
    with Pool(2) as pool:
        for band in BANDS:
            res = pool.map(ea.run_task, cells(band))
            for sg in SIGMAS:
                for grp, scs in (("B", ("B",)), ("A-D pooled", ("A", "B", "C", "D")), ("negatives E1+E2", ("E1", "E2"))):
                    for det in ("A", "B"):
                        ci = IDX[det]; sysrows = []
                        for o in res:
                            for a in o["agg"]:
                                if a["sigma"] != sg or a["pmiss"] != 0 or a["scn"] not in scs: continue
                                c = a["cnt"][ci]; sysrows.append((a["n_pos"], a["n_neg"], c[0], c[1], c[3], c[4], c[5]))
                        if not sysrows: continue
                        S = np.array(sysrows, float)
                        for name, num, den in (("hit", S[:, 2], S[:, 0]), ("wrong_pair", S[:, 3], S[:, 0]), ("unc_pos", S[:, 4], S[:, 0]),
                                               ("false_alarm", S[:, 5], S[:, 1]), ("unc_neg", S[:, 6], S[:, 1])):
                            pt, lo, hi = boot(num, den, rng)
                            rows.append([f"{band[0]}-{band[1]}", sg, grp, det, name, f"{pt:.4f}", f"{lo:.4f}", f"{hi:.4f}", int(S[:, 0].sum()), int(S[:, 1].sum()), len(S)])
            print(band, "done %.0fs" % (time.time() - t0), flush=True)
    with open(os.path.join(OUT, "band_sensitivity.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["band", "sigma", "group", "detector", "metric", "value", "ci_lo", "ci_hi", "n_pos_windows", "n_neg_windows", "n_systems"]); w.writerows(rows)
