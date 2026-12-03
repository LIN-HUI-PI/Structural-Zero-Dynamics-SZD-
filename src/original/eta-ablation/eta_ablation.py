"""SZD eta ablation v0.1 (new seeds; original experiments untouched; imports the generators/system code of ../blind-collision-detection).
q = d^2 A / 2 (complex), eta = |q|.  d(d^2)/dt = -8 alpha (1 - q).
Detectors A-D share base thresholds (gmin, closing band), observations and seeds:
  A distance+closing(+noise ratio)   B A + eta gate   C A + q time correction (no gate; invalid-q fallback recorded)   D A + eta gate + q time correction
E (pure coupling) is evaluated at pair level: it is not a collision predictor.
Run: python3 -I eta_ablation.py [quick]
"""
import csv, gzip, json, os, sys, time, zlib, importlib.util
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata, spearmanr
from multiprocessing import Pool
OUT = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("bd", os.path.join(OUT, "..", "blind-collision-detection", "blind_detection.py"))
bd = importlib.util.module_from_spec(spec); spec.loader.exec_module(bd)
ALPHA, TW, DELTA, DT = bd.ALPHA, bd.TW, bd.DELTA, bd.DT
SEED2 = 20261128; QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"
EG = (0.05, 0.1, 0.2, 0.5, 1.0)
CONFIGS = [("A", None)] + [("B", e) for e in EG] + [("C", None)] + [("D", e) for e in EG]
BASE_GRID = [dict(gmin=g, band=b) for g in (2, 3, 5, 8) for b in ((0.5, 1.5), (0.3, 2.0), (0.7, 1.3))]
Q_DOMAIN = 0.9      # |q| < Q_DOMAIN: principal-branch correction used; else fallback tau_iso (recorded as qinv)

def pair_geometry(z):
    n = len(z); iu, ju = np.triu_indices(n, 1)
    d = z[iu] - z[ju]; Dm = z[:, None] - z[None, :]
    with np.errstate(divide="ignore", invalid="ignore"): inv = 1.0 / Dm
    inv[np.diag_indices(n)] = 0
    A = (inv @ inv.T)[iu, ju]
    return iu, ju, d, A

def features(zn, zp, sigma):
    iu, ju, d, A = pair_geometry(zn); w = d*d; W = w.real
    varW = 8*np.abs(d)**2*sigma**2 + 16*sigma**4
    q = w*A/2; eta = np.abs(q); tau_iso = W/(8*ALPHA)
    tau_cor = tau_iso.copy(); m = (eta < Q_DOMAIN) & (eta > 1e-12)
    tau_cor[m] = tau_iso[m] * (-np.log(1 - q[m]) / q[m]).real
    qinv = ~(eta < Q_DOMAIN) | np.isnan(eta)
    rho = np.full(len(iu), np.nan); srho = np.full(len(iu), np.nan)
    if len(zp) >= 2:
        C = np.abs(zn[:, None] - zp[None, :]); r, c = linear_sum_assignment(C)
        mm = -np.ones(len(zn), int); mm[r] = c
        mi, mj = mm[iu], mm[ju]; v = (mi >= 0) & (mj >= 0)
        dp = zp[mi[v]] - zp[mj[v]]; Wp = (dp*dp).real; varWp = 8*np.abs(dp)**2*sigma**2 + 16*sigma**4
        rho[v] = (W[v] - Wp) / (-8*ALPHA*DELTA); srho[v] = np.sqrt(varW[v] + varWp) / (8*ALPHA*DELTA)
    return dict(iu=iu, ju=ju, W=W, sW=np.sqrt(varW), g=np.abs(d)/sigma, eta=eta, q=q, tau_iso=tau_iso, tau_cor=tau_cor,
                qinv=qinv, rho=rho, srho=srho)

def decide(F, base, variant, emax):
    pool = (F["tau_iso"] < 2*TW) & (F["W"] > -2*F["sW"])
    if not pool.any(): return 0, None, np.nan, 0
    lo, hi = base["band"]; rho, sr = F["rho"], F["srho"]
    with np.errstate(invalid="ignore"):
        reject = ((rho + 2*sr) < lo) | ((rho - 2*sr) > hi); okc = ((rho - 2*sr) >= lo) & ((rho + 2*sr) <= hi)
    okn = F["g"] >= base["gmin"]
    corr = variant in ("C", "D"); tau_est = F["tau_cor"] if corr else F["tau_iso"]
    env_ok = (F["eta"] <= emax) if variant in ("B", "D") else np.ones(len(rho), bool)
    cand = pool & (tau_est < TW) & ~reject
    good = cand & okc & okn & env_ok
    if good.any():
        k = int(np.argmin(np.where(good, tau_est, np.inf)))
        return 2, (F["iu"][k], F["ju"][k]), float(tau_est[k]), int(corr and F["qinv"][k])
    return (1, None, np.nan, 0) if cand.any() else (0, None, np.nan, 0)

def within_window_auc(score_pos, score_neg):
    if len(score_pos) == 0 or len(score_neg) == 0: return np.nan
    s = np.asarray(score_pos)[:, None]; n = np.asarray(score_neg)[None, :]
    return float(np.mean((s > n) + 0.5*(s == n)))

# ------------------------------------------------------------------ worker
def run_task(task):
    phase, scn, N, sigma, pmiss, nsys, ntr, base, emax = task
    gen = scn[:-1] if scn.endswith("F") else scn
    rng = np.random.default_rng(np.random.SeedSequence([SEED2, phase, zlib.crc32(scn.encode()), N, int(sigma*1e4), int(pmiss*100)]))
    cal, raw, agg, erows = [], [], [], []
    for si in range(nsys):
        S = bd.System(gen, N, rng)
        cnt = np.zeros((len(CONFIGS), 8)); n_pos = n_neg = n_all = 0
        coll_rows = []; wauc = []
        for tr in range(ntr):
            for t in S.ts:
                k = round(t/DT); zt, _ = S.states[k]; zpt, _ = S.states[k - round(DELTA/DT)]
                lab, tau, pairs = S.label(t)
                if lab == "amb": continue
                kn = np.where(rng.random(len(zt)) >= pmiss)[0]; kp = np.where(rng.random(len(zpt)) >= pmiss)[0]
                zn = zt[kn] + sigma*(rng.standard_normal(len(kn)) + 1j*rng.standard_normal(len(kn)))
                zp = zpt[kp] + sigma*(rng.standard_normal(len(kp)) + 1j*rng.standard_normal(len(kp)))
                n_all += 1; n_pos += lab == "pos"; n_neg += lab == "neg"
                meta = (phase, scn, N, sigma, pmiss, si, tr, round(t, 4), lab, tau)
                if len(zn) < 2:                       # fewer than two observed roots: UNCERTAIN, window kept
                    for ci in range(len(CONFIGS)):
                        cnt[ci, 3 if lab == "pos" else 5] += 1; cnt[ci, 6] += 1
                    if phase == 1: cal.append((meta, None, None))
                    else: raw.append(meta + (len(zn), 0) + (1, -1, np.nan, 0)*4)
                    continue
                F = features(zn, zp, sigma)
                ti, tj = kn[F["iu"]], kn[F["ju"]]
                isc = np.array([(min(a, b), max(a, b)) in pairs for a, b in zip(ti, tj)]) if lab == "pos" else np.zeros(len(ti), bool)
                if phase == 1:
                    keep = {q: F[q] for q in ("W", "sW", "g", "eta", "tau_iso", "tau_cor", "qinv", "rho", "srho")}
                    cal.append((meta, {a: (b.astype(np.float32) if b.dtype != bool else b) for a, b in keep.items()}, isc)); continue
                prim = []
                for ci, (v, e) in enumerate(CONFIGS):
                    out, pr, te, fb = decide(F, base, v, e if e is not None else 0)
                    pok = -1
                    if out == 2:
                        pok = int(isc[[(F["iu"] == pr[0]) & (F["ju"] == pr[1])][0]][0]) if lab == "pos" else 0
                    if lab == "pos":
                        cnt[ci, 0] += (out == 2 and pok == 1); cnt[ci, 1] += (out == 2 and pok == 0); cnt[ci, 2] += out == 0; cnt[ci, 3] += out == 1
                    else:
                        cnt[ci, 4] += out == 2; cnt[ci, 5] += out == 1
                    cnt[ci, 6] += out == 1; cnt[ci, 7] += fb
                    if (v, e) in (("A", None), ("B", emax), ("C", None), ("D", emax)): prim += [out, pok, te, fb]
                raw.append(meta + (len(zn), int(F["qinv"].any())) + tuple(prim))
                # ---- E: pair-level coupling analysis (positives, B/C, no missing roots)
                if lab == "pos" and pmiss == 0 and scn in ("B", "C") and isc.any() and (~isc).any():
                    zi, zj, dt_, At = pair_geometry(zt); qt = dt_*dt_*At/2
                    G = np.abs(zn[F["iu"]] - zn[F["ju"]]); mis = np.abs(F["rho"] - 1); mis = np.where(np.isnan(mis), 1e9, mis)
                    pos_i = np.where(isc)[0]; neg_i = np.where(~isc)[0]
                    a_eta = within_window_auc(-F["eta"][pos_i], -F["eta"][neg_i]); a_G = within_window_auc(-G[pos_i], -G[neg_i])
                    a_rho = within_window_auc(-mis[pos_i], -mis[neg_i])
                    # distance-matched negatives: |log(G/G_coll)| < log 1.25 for at least one colliding pair
                    m_aeta, m_arho, m_n = [], [], 0
                    for p in pos_i:
                        nm = neg_i[np.abs(np.log(G[neg_i] / G[p])) < np.log(1.25)]
                        if len(nm): m_aeta.append(within_window_auc([-F["eta"][p]], -F["eta"][nm])); m_arho.append(within_window_auc([-mis[p]], -mis[nm])); m_n += 1
                    p0 = pos_i[0]; tru = (dt_[p0]**2).real / (8*ALPHA)
                    coll_rows.append((si, tr, round(t, 4), tau, F["eta"][p0], np.abs(qt[p0]), qt[p0].real, qt[p0].imag,
                                      (tru - tau)/tau, (F["tau_iso"][p0] - tau)/tau, G[p0], a_eta, a_G, a_rho,
                                      np.mean(m_aeta) if m_aeta else np.nan, np.mean(m_arho) if m_arho else np.nan, m_n))
        agg.append(dict(scn=scn, N=N, sigma=sigma, pmiss=pmiss, system=si, n_pos=n_pos, n_neg=n_neg, n_all=n_all, cnt=cnt))
        erows += [(scn, N, sigma, pmiss) + r for r in coll_rows]
    return dict(cal=cal, raw=raw, agg=agg, erows=erows)

def tasks_for(phase, base, emax, nsys, ntr):
    sig = (1e-3, 1e-2, 3e-2) if phase == 1 else (1e-3, 1e-2, 5e-2)
    combos = [("A", 2)] + [("B", n) for n in (4, 6, 8)] + [("C", n) for n in (4, 6, 8)] + [("D", n) for n in (2, 4, 6, 8)] \
        + [("E1", n) for n in (2, 4, 6, 8)] + [("E2", n) for n in (2, 4, 6, 8)]
    T = [(phase, s, N, g, 0.0, nsys, ntr, base, emax) for s, N in combos for g in sig]
    fs = ((0.01, 0.2), (0.03, 0.2)) if phase == 1 else ((0.05, 0.2), (0.05, 0.4), (0.1, 0.2), (0.1, 0.4))
    T += [(phase, s + "F", N, g, pm, nsys, ntr, base, emax) for s, N in (("A", 2), ("B", 4), ("B", 6), ("B", 8)) for g, pm in fs]
    return T

def decide_stored(Fs, base, variant, emax):
    n = len(Fs["W"]); G = dict(Fs); G["iu"] = np.arange(n); G["ju"] = np.arange(n)
    out, pr, te, fb = decide(G, base, variant, emax); return out, (pr[0] if pr is not None else None)

def calibrate(pool):
    nsys, ntr = (2, 3) if QUICK else (5, 6)
    W = [w for o in pool.map(run_task, tasks_for(1, None, None, nsys, ntr)) for w in o["cal"]]
    print("calibration windows:", len(W), flush=True)
    def ev(variant, base, emax):
        h = p = f = n = 0
        for meta, Fs, isc in W:
            lab = meta[8]
            if lab == "amb": continue
            if Fs is None: out, pr = 1, None
            else: out, pr = decide_stored(Fs, base, variant, emax)
            if lab == "pos":
                p += 1; h += (out == 2 and bool(isc[pr]))
            else:
                n += 1; f += out == 2
        return h/max(p, 1), f/max(n, 1)
    log = []; best = None
    for b in BASE_GRID:
        h, f = ev("A", b, 0); J = h - 10*f; log.append(["A", b["gmin"], b["band"][0], b["band"][1], "", f"{h:.4f}", f"{f:.4f}", f"{J:.4f}"])
        if best is None or J > best[0] + 1e-12: best = (J, b)
    base = best[1]; print("base thresholds (from A):", base, "J=%.3f" % best[0], flush=True)
    bj = None
    for e in EG:
        h, f = ev("B", base, e); J = h - 10*f; log.append(["B", base["gmin"], base["band"][0], base["band"][1], e, f"{h:.4f}", f"{f:.4f}", f"{J:.4f}"])
        if bj is None or J > bj[0] + 1e-12: bj = (J, e)
    print("eta_max (from B, base frozen):", bj[1], "J=%.3f" % bj[0], flush=True)
    return base, bj[1], log

if __name__ == "__main__":
    t0 = time.time()
    with Pool(2) as pool:
        base, emax, log = calibrate(pool)
        with open(os.path.join(OUT, "calibration_grid.csv"), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["detector", "gmin", "band_lo", "band_hi", "eta_max", "hit", "false_alarm", "J=hit-10FA"]); w.writerows(log)
        json.dump(dict(seed=SEED2, alpha=ALPHA, Tw=TW, delta=DELTA, dt=DT, q_domain=Q_DOMAIN, base=dict(gmin=base["gmin"], band=list(base["band"])), eta_max_primary=emax, eta_grid=list(EG)),
                  open(os.path.join(OUT, "calibration.json"), "w"), indent=1)
        nsys, ntr = (3, 3) if QUICK else (12, 8)
        res = pool.map(run_task, tasks_for(2, base, emax, nsys, ntr))
    raw = [r for o in res for r in o["raw"]]
    with gzip.open(os.path.join(OUT, "windows_raw.csv.gz"), "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["phase", "scenario", "N", "sigma", "p_miss", "system", "trial", "t", "label", "tau_next", "n_observed", "qinv_any"] + [f"{d}_{c}" for d in "ABCD" for c in ("out", "pair_ok", "tau_est", "fallback")])
        for r in raw: w.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in r])
    with open(os.path.join(OUT, "per_system_counts.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["scenario", "N", "sigma", "p_miss", "system", "n_pos", "n_neg", "n_all", "config", "eta_max", "pos_hit", "pos_wrong", "pos_none", "pos_unc", "neg_fa", "neg_unc", "all_unc", "fallback_alerts"])
        for o in res:
            for a in o["agg"]:
                for ci, (v, e) in enumerate(CONFIGS): w.writerow([a["scn"], a["N"], a["sigma"], a["pmiss"], a["system"], a["n_pos"], a["n_neg"], a["n_all"], v, "" if e is None else e] + [int(x) for x in a["cnt"][ci]])
    with gzip.open(os.path.join(OUT, "pair_level_E.csv.gz"), "wt", newline="") as fh:
        w = csv.writer(fh); w.writerow(["scenario", "N", "sigma", "p_miss", "system", "trial", "t", "tau_next", "eta_obs", "eta_true", "reQ_true", "imQ_true", "relerr_tau_iso_exact", "relerr_tau_iso_obs", "G_coll_obs",
                                         "auc_eta", "auc_G", "auc_closing", "auc_eta_Gmatched", "auc_closing_Gmatched", "n_Gmatched"])
        for o in res:
            for r in o["erows"]: w.writerow([f"{v:.6g}" if isinstance(v, (float, np.floating)) else v for v in r])
    print("done: windows %d  time %.0fs  base=%s eta_max=%s" % (len(raw), time.time() - t0, base, emax))
