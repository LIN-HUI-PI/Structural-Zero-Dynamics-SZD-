"""SZD Blind Collision Detection v0.1.
The detector receives only noisy (possibly missing) complex root observations at two snapshots (t and t - DELTA), the noise level sigma,
alpha and the warning horizon TW. It receives no pair, no collision time, no label.
Outputs per window: 0 NONE, 1 UNCERTAIN, 2 ALERT(pair).  Detectors: 'dist' (distance only), 'noeta' (distance+closing+noise ratio), 'full' (+ eta gate and eta-corrected tau).
Thresholds are calibrated on separate systems/seeds (phase 1) and frozen before the test phase (phase 2).
Run: python3 -I blind_detection.py [quick]
"""
import csv, gzip, itertools, json, os, sys, time, zlib
import numpy as np
from numpy.polynomial import polynomial as Pl
from scipy.optimize import linear_sum_assignment
from multiprocessing import Pool

OUT = os.path.dirname(os.path.abspath(__file__))
ALPHA = 0.5; TW = 0.06; DELTA = 0.04; DT = 0.01; TMAX = 1.0; REAL_TOL = 1e-6
BASE_SEED = 20261127
QUICK = len(sys.argv) > 1 and sys.argv[1] == "quick"
DETECTORS = ("dist", "noeta", "full")

# ---------------------------------------------------------------- polynomial heat flow (spec sec. 1), beta = 0
def heat(c, s):
    out = np.zeros(len(c), complex); d = np.array(c, complex); m = 0; f = 1.0
    while len(d) > 0 and np.any(d != 0):
        out[:len(d)] += s**m / f * d
        d = Pl.polyder(d, 2) if len(d) > 2 else np.array([0j]); m += 1; f *= m
    return out
def roots_at(c0, t, a): return np.roots(heat(c0, a*t)[::-1])
def ordered(r):
    re = np.abs(r.imag) < REAL_TOL
    reals = np.sort(r[re].real).astype(complex)
    cx = r[~re]; cx = cx[np.lexsort((cx.imag, cx.real))]
    return np.concatenate([reals, cx]), int(re.sum())
def nreal(c0, t, a): return int((np.abs(roots_at(c0, t, a).imag) < REAL_TOL).sum())

def events(c0, a, tend):
    """collision events = drops in the number of real roots; returns list of (t_e, set of (k,k+1) true pairs)"""
    ts = np.arange(0, tend + 1e-9, 0.002); n_prev = nreal(c0, 0.0, a); ev = []
    for t0, t1 in zip(ts[:-1], ts[1:]):
        n1 = nreal(c0, t1, a)
        if n1 < n_prev:
            lo, hi = t0, t1
            for _ in range(60):
                mid = (lo + hi) / 2
                if nreal(c0, mid, a) == n_prev: lo = mid
                else: hi = mid
            te = (lo + hi) / 2
            sr = np.sort(roots_at(c0, te - 1e-5, a).real[np.abs(roots_at(c0, te - 1e-5, a).imag) < REAL_TOL])
            gaps = np.diff(sr); m = max(1, (n_prev - n1) // 2)
            pairs = {(int(k), int(k) + 1) for k in np.argsort(gaps)[:m]}
            ev.append((te, pairs, n_prev - n1)); n_prev = n1
        else: n_prev = n1
    return ev

# ---------------------------------------------------------------- system generators
def rand_roots(n, rng, lo=0.4, hi=1.2):
    g = rng.uniform(lo, hi, n - 1); r = np.concatenate([[0], np.cumsum(g)]); return r - r.mean()
def make_system(scn, N, rng):
    """returns (roots0 real array, signed alpha factor a)"""
    if scn == "A": d = rng.uniform(0.6, 1.6); return np.array([-d/2, d/2]), ALPHA
    if scn == "B": return rand_roots(N, rng), ALPHA
    if scn == "D": return rand_roots(N, rng), -ALPHA
    if scn in ("E1", "E2"):
        if N == 2: return np.array([0.0, rng.uniform(0.2, 0.35)]), (ALPHA/200 if scn == "E1" else -ALPHA)
        r = rand_roots(N, rng); k = int(rng.integers(0, N-1)); gap = rng.uniform(0.2, 0.35)
        sh = gap - (r[k+1] - r[k]); r[k+1:] += sh
        return r - r.mean(), (ALPHA/200 if scn == "E1" else -ALPHA)
    if scn == "C":   # three-root cluster {-s,0,s} plus far roots on both sides
        s = rng.uniform(0.25, 0.4); cl = np.array([-s, 0.0, s]); extra = N - 3; left = extra // 2; right = extra - left
        R = list(cl); x = s + rng.uniform(1.2, 1.6)
        for _ in range(right): R.append(x); x += rng.uniform(0.5, 1.0)
        x = -s - rng.uniform(1.2, 1.6)
        for _ in range(left): R.append(x); x -= rng.uniform(0.5, 1.0)
        return np.sort(np.array(R)), ALPHA
    raise ValueError(scn)

class System:
    def __init__(self, scn, N, rng):
        r0, self.a = make_system(scn, N, rng); self.N = N
        self.c0 = np.poly(r0)[::-1].astype(float)
        self.ev = events(self.c0, self.a, TMAX + 2*TW) if self.a > 0 else []
        self.ts = np.arange(round(DELTA/DT), int(round(TMAX/DT)) + 1) * DT
        self.states = {}
        for t in np.concatenate([self.ts, self.ts - DELTA]):
            if round(t/DT) not in self.states:
                z, nr = ordered(roots_at(self.c0, t, self.a)); self.states[round(t/DT)] = (z, nr)
        if self.a < 0: assert all(self.states[k][1] == N for k in self.states), "backward flow lost real roots"
    def label(self, t):
        nxt = [e for e in self.ev if e[0] > t]
        if not nxt: return "neg", np.inf, set()
        te, pairs, _ = nxt[0]; tau = te - t
        return ("pos" if tau <= TW else "amb" if tau <= 2*TW else "neg"), tau, pairs

# ---------------------------------------------------------------- features and decisions
def features(zn, zp, sigma):
    n = len(zn); iu, ju = np.triu_indices(n, 1)
    d = zn[iu] - zn[ju]; w = d*d; W = w.real
    varW = 8*np.abs(d)**2*sigma**2 + 16*sigma**4
    Dm = zn[:, None] - zn[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        inv = 1.0 / Dm
    inv[np.diag_indices(n)] = 0
    A = (inv @ inv.T)[iu, ju]
    x = w * A / 2; eta = np.abs(x)
    tau_iso = W / (8*ALPHA)
    tau_cor = np.full(len(iu), np.nan)
    ok = (eta < 0.9) & (eta > 1e-12)
    tau_cor[ok] = tau_iso[ok] * (-np.log(1 - x[ok]) / x[ok]).real
    small = eta <= 1e-12; tau_cor[small] = tau_iso[small]
    rho = np.full(len(iu), np.nan); srho = np.full(len(iu), np.nan)
    if len(zp) >= 2:
        C = np.abs(zn[:, None] - zp[None, :]); r, c = linear_sum_assignment(C)
        m = -np.ones(n, int); m[r] = c
        mi, mj = m[iu], m[ju]; v = (mi >= 0) & (mj >= 0)
        dp = zp[mi[v]] - zp[mj[v]]; Wp = (dp*dp).real
        varWp = 8*np.abs(dp)**2*sigma**2 + 16*sigma**4
        rho[v] = (W[v] - Wp) / (-8*ALPHA*DELTA)
        srho[v] = np.sqrt(varW[v] + varWp) / (8*ALPHA*DELTA)
    return dict(iu=iu, ju=ju, absd2=np.abs(d)**2, W=W, sW=np.sqrt(varW), g=np.abs(d)/sigma, eta=eta,
                tau_iso=tau_iso, tau_cor=tau_cor, rho=rho, srho=srho)

def decide(F, p, det, sigma):
    """returns (output 0/1/2, pair (i,j) or None, tau_est)"""
    if det == "dist":
        tau = (F["absd2"] - 4*sigma**2) / (8*ALPHA); k = int(np.argmin(tau))
        return (2, (F["iu"][k], F["ju"][k]), float(tau[k])) if tau[k] < TW else (0, None, np.nan)
    cand = (F["tau_iso"] < TW) & (F["W"] > -2*F["sW"])
    if not cand.any(): return 0, None, np.nan
    lo, hi = p["band"]; rho, sr = F["rho"], F["srho"]
    with np.errstate(invalid="ignore"):
        reject = ((rho + 2*sr) < lo) | ((rho - 2*sr) > hi)
        okc = ((rho - 2*sr) >= lo) & ((rho + 2*sr) <= hi)
    okn = F["g"] >= p["gmin"]
    if det == "full":
        tau_est = F["tau_cor"]; oke = (F["eta"] <= p["eta"]) & np.isfinite(F["tau_cor"]) & (F["tau_cor"] < TW)
    else:
        tau_est = F["tau_iso"]; oke = np.ones(len(rho), bool)
    good = cand & ~reject & okc & okn & oke
    if good.any():
        k = int(np.argmin(np.where(good, tau_est, np.inf)))
        return 2, (F["iu"][k], F["ju"][k]), float(tau_est[k])
    unsure = cand & ~reject
    return (1, None, np.nan) if unsure.any() else (0, None, np.nan)

PARAM_GRID = {
    "noeta": [dict(gmin=g, band=b) for g in (2, 3, 5, 8) for b in ((0.5, 1.5), (0.3, 2.0), (0.7, 1.3))],
    "full": [dict(gmin=g, band=b, eta=e) for g in (2, 3, 5, 8) for b in ((0.5, 1.5), (0.3, 2.0), (0.7, 1.3)) for e in (0.1, 0.2, 0.5, 1.0)],
}

# ---------------------------------------------------------------- one task = (phase, scenario, N, sigma, pmiss)
def run_task(task):
    phase, scn, N, sigma, pmiss, nsys, ntr, params = task
    gen = scn[:-1] if scn.endswith("F") else scn          # "AF"/"BF" = scenario F (strong noise / missing) built on A or B
    ss = np.random.SeedSequence([BASE_SEED, phase, zlib.crc32(scn.encode()), N, int(sigma*1e4), int(pmiss*100)])
    rng = np.random.default_rng(ss)
    rows = []; feats_store = []
    for si in range(nsys):
        S = System(gen, N, rng)
        for tr in range(ntr):
            for t in S.ts:
                k = round(t/DT); zn_t, _ = S.states[k]; zp_t, _ = S.states[k - round(DELTA/DT)]
                lab, tau, pairs = S.label(t)
                if lab == "amb": continue
                kn = np.where(rng.random(len(zn_t)) >= pmiss)[0]; kp = np.where(rng.random(len(zp_t)) >= pmiss)[0]
                zn = zn_t[kn] + sigma*(rng.standard_normal(len(kn)) + 1j*rng.standard_normal(len(kn)))
                zp = zp_t[kp] + sigma*(rng.standard_normal(len(kp)) + 1j*rng.standard_normal(len(kp)))
                if len(zn) < 2: continue
                F = features(zn, zp, sigma)
                meta = (phase, scn, N, sigma, pmiss, si, tr, round(t, 4), lab, tau)
                if phase == 1:
                    keep = {q: F[q].astype(np.float32) for q in ("absd2", "W", "sW", "g", "eta", "tau_iso", "tau_cor", "rho", "srho")}
                    ti = kn[F["iu"]]; tj = kn[F["ju"]]
                    ok = np.array([(min(a, b), max(a, b)) in pairs for a, b in zip(ti, tj)]) if lab == "pos" else np.zeros(len(ti), bool)
                    feats_store.append((meta, keep, ok))
                else:
                    res = []
                    for det in DETECTORS:
                        out, pr, te = decide(F, params.get(det, {}), det, sigma)
                        pok = -1
                        if out == 2:
                            a, b = kn[pr[0]], kn[pr[1]]; pok = int((min(a, b), max(a, b)) in pairs) if lab == "pos" else 0
                        res += [out, pok, te]
                    rows.append(meta + tuple(res))
    return feats_store if phase == 1 else rows

def tasks_for(phase, params, nsys, ntr):
    T = []
    sig = (1e-3, 1e-2, 3e-2) if phase == 1 else (1e-3, 1e-2, 5e-2)
    combos = [("A", 2)] + [("B", n) for n in (4, 6, 8)] + [("C", n) for n in (4, 6, 8)] + [("D", n) for n in (2, 4, 6, 8)] \
        + [("E1", n) for n in (2, 4, 6, 8)] + [("E2", n) for n in (2, 4, 6, 8)]
    for scn, N in combos:
        for s in sig: T.append((phase, scn, N, s, 0.0, nsys, ntr, params))
    fs = ((0.01, 0.2), (0.03, 0.2)) if phase == 1 else ((0.05, 0.2), (0.05, 0.4), (0.1, 0.2), (0.1, 0.4))
    for scn, N in (("A", 2), ("B", 4), ("B", 6), ("B", 8)):
        for s, pm in fs: T.append((phase, scn + "F", N, s, pm, nsys, ntr, params))
    return T

def calibrate(pool):
    nsys, ntr = (2, 3) if QUICK else (5, 6)
    T = tasks_for(1, {}, nsys, ntr)
    # scenario code "AF"/"BF" -> reuse generator of first letter
    out = pool.map(run_task_cal, T)
    W = [w for o in out for w in o]
    print("calibration windows:", len(W), flush=True)
    def evaluate(det, p):
        hit = pos = fa = neg = 0
        for meta, F, ok in W:
            lab = meta[8]
            if lab == "amb": continue
            F2 = dict(F); F2["iu"] = None
            out, pr, te = decide_stored(F2, p, det, meta[3])
            if lab == "pos":
                pos += 1
                if out == 2 and ok[pr] : hit += 1
            else:
                neg += 1
                if out == 2: fa += 1
        return hit / max(pos, 1), fa / max(neg, 1)
    best = {}; log = []
    for det in ("noeta", "full"):
        bj = None
        for p in PARAM_GRID[det]:
            h, f = evaluate(det, p); J = h - 10*f; log.append([det, p["gmin"], p["band"][0], p["band"][1], p.get("eta", ""), f"{h:.4f}", f"{f:.4f}", f"{J:.4f}"])
            if bj is None or J > bj[0] + 1e-12: bj = (J, p)
        best[det] = bj[1]; print(det, "chosen", bj[1], "J=%.3f" % bj[0], flush=True)
    return best, log

def run_task_cal(task): return run_task(task)

def run_task_test(task):
    return run_task_cal(task)

def decide_stored(F, p, det, sigma):
    """decide() on stored (index-based) features: pair index into stored arrays"""
    n = len(F["W"])
    G = dict(F); G["iu"] = np.arange(n); G["ju"] = np.arange(n)
    out, pr, te = decide(G, p, det, sigma)
    return out, (pr[0] if pr is not None else None), te

if __name__ == "__main__":
    t0 = time.time()
    with Pool(2) as pool:
        best, log = calibrate(pool)
        with open(os.path.join(OUT, "calibration_grid.csv"), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["detector", "gmin", "band_lo", "band_hi", "eta_max", "hit", "false_alarm", "J=hit-10FA"]); w.writerows(log)
        json.dump({"seed": BASE_SEED, "alpha": ALPHA, "Tw": TW, "delta": DELTA, "dt": DT, "params": {k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()} for k, v in best.items()}},
                  open(os.path.join(OUT, "calibration.json"), "w"), indent=1)
        nsys, ntr = (2, 3) if QUICK else (6, 10)
        T = tasks_for(2, best, nsys, ntr)
        out = pool.map(run_task_test, T)
    rows = [r for o in out for r in o]
    with gzip.open(os.path.join(OUT, "windows_raw.csv.gz"), "wt", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["phase", "scenario", "N", "sigma", "p_miss", "system", "trial", "t", "label", "tau_next"] + [f"{d}_{q}" for d in DETECTORS for q in ("out", "pair_ok", "tau_est")])
        for r in rows: w.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in r])
    print("test windows:", len(rows), "time %.0fs" % (time.time() - t0))
