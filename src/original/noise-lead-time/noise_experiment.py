"""SZD: detectability of a pair collision under root-position noise. Builds on ../eta-precursor (spec sec. 6-7).
Observed roots = true real roots + N(0, sigma^2) i.i.d. Estimators of remaining time tau = t_c - t:
  iso    : d_hat^2 / (8 alpha)
  iso_bc : (d_hat^2 - 2 sigma^2) / (8 alpha)      (bias correction, sigma known)
  fA     : frozen-A correction from all noisy roots (see eta_report.md), bias-corrected w
Run: python3 -I noise_experiment.py"""
import csv, os
import numpy as np
from numpy.polynomial import polynomial as Pl
OUT = os.path.dirname(os.path.abspath(__file__))
alpha = 0.5; rng = np.random.default_rng(20261127); NT = 2000

def heat(c, s):
    out = np.zeros(len(c), complex); d = np.array(c, complex); m = 0; f = 1.0
    while len(d) > 0 and np.any(d != 0):
        out[:len(d)] += s**m / f * d
        d = Pl.polyder(d, 2) if len(d) > 2 else np.array([0j]); m += 1; f *= m
    return out
def roots_at(c0, t): return np.sort(np.roots(heat(c0, alpha*t)[::-1]).real)
def all_real(c0, t): return np.abs(np.roots(heat(c0, alpha*t)[::-1]).imag).max() < 1e-9
def first_collision(c0):
    lo = 0.0; hi = None
    for t in np.linspace(0, 5, 5001):
        if not all_real(c0, t): hi = t; break
        lo = t
    for _ in range(80):
        mid = (lo+hi)/2; lo, hi = (mid, hi) if all_real(c0, mid) else (lo, mid)
    return (lo+hi)/2

cases = {"E04": np.poly([-2,-1,1,2])[::-1], "N5_strong_env": np.poly([-3,-0.5,0.4,1.0,2.2])[::-1]}
sigmas = [1e-4, 1e-3, 1e-2, 5e-2]
rem_grid = np.geomspace(1e-6, 1.0, 60)        # remaining time as fraction of t_c

def estimates(s_obs, k, sigma):
    s1, s2 = s_obs[:, k+1], s_obs[:, k]; d = s1 - s2; w = d*d
    iso = w/(8*alpha); wbc = w - 2*sigma**2; isobc = wbc/(8*alpha)
    others = np.delete(s_obs, [k, k+1], axis=1)
    A = np.sum(1/((s1[:, None]-others)*(s2[:, None]-others)), axis=1)
    arg = 1 - A*wbc/2
    with np.errstate(all="ignore"):
        fA = np.where((arg > 0) & (np.abs(A) > 1e-14) & (wbc > 0), -np.log(arg)/(4*alpha*A), np.nan)
    return iso, isobc, fA

summ = []; tau_floor = []; det = []
for name, c0 in cases.items():
    c0 = np.real_if_close(c0).astype(float); tc = first_collision(c0)
    s_pre = roots_at(c0, tc*(1-1e-6)); k = int(np.argmin(np.diff(s_pre)))
    for sigma in sigmas:
        ok = []
        for fr in rem_grid:
            t = tc*(1-fr); s = roots_at(c0, t); tau = tc - t
            obs = s[None, :] + rng.normal(0, sigma, (NT, len(s)))
            obs = np.sort(obs, axis=1)
            iso, isobc, fA = estimates(obs, k, sigma)
            ratio = isobc/tau
            good = np.mean(np.abs(ratio-1) <= 0.5)
            ok.append(good >= 0.9)
            if any(abs(fr-g) < 0.5*g*0.15 for g in (0.5, 0.2, 0.05, 0.005)):
                for lab, est in (("iso", iso), ("iso_bc", isobc), ("frozenA_bc", fA)):
                    r = est/tau; r = r[np.isfinite(r)]
                    summ.append([name, sigma, f"{fr:.4f}", f"{tau:.4e}", lab, len(r)/NT,
                                 np.median(r), np.percentile(r, 5), np.percentile(r, 95)])
        ok = np.array(ok)
        # floor: smallest remaining fraction such that criterion holds for all grid points >= it
        idx = len(rem_grid)
        for i in range(len(rem_grid)-1, -1, -1):
            if ok[i]: idx = i
            else: break
        floor = rem_grid[idx]*tc if idx < len(rem_grid) else np.nan
        tau_floor.append([name, sigma, f"{floor:.4e}", f"{10.8*sigma**2/alpha:.4e}"])
        # detection: alert if iso_bc < Tw ; positives tau<=Tw, negatives tau>=2Tw ; Tw = 0.2 tc ; time grid uniform in [0, tc)
        Tw = 0.2*tc; hit = []; fa = []
        for t in np.linspace(0, tc*(1-1e-3), 120):
            s = roots_at(c0, t); tau = tc - t
            if tau > Tw and tau < 2*Tw: continue
            obs = np.sort(s[None, :] + rng.normal(0, sigma, (NT, len(s))), axis=1)
            _, isobc, _ = estimates(obs, k, sigma)
            alert = np.mean(isobc < Tw)
            (hit if tau <= Tw else fa).append(alert)
        det.append([name, sigma, f"{Tw:.4f}", f"{np.mean(hit):.4f}", f"{np.mean(fa):.4f}"])
        print(name, "sigma=%g" % sigma, "floor tau=%s theory~%.2e hit=%.3f falarm=%.3f" % (tau_floor[-1][2], 10.8*sigma**2/alpha, np.mean(hit), np.mean(fa)))

def dump(fn, hdr, rows):
    with open(os.path.join(OUT, fn), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(hdr)
        for r in rows: w.writerow([f"{x:.5g}" if isinstance(x, (float, np.floating)) else x for x in r])
dump("estimator_ratio.csv", ["case","sigma","remaining_frac","tau","estimator","valid_frac","median_ratio","p5_ratio","p95_ratio"], summ)
dump("lead_time_floor.csv", ["case","sigma","tau_floor_measured","tau_floor_rule_of_thumb_10.8sigma^2/alpha"], tau_floor)
dump("detection.csv", ["case","sigma","T_warning","hit_rate_tau<=Tw","false_alarm_rate_tau>=2Tw"], det)
