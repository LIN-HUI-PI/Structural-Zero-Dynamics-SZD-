"""SZD: collision alert without knowing which pair collides, with non-collision controls.
Detector D1 (gap only): alert if min over adjacent pairs of (d_hat^2 - 2 sigma^2)/(8 alpha) < Tw.
Detector D2 (gap + closing): D1's pair must also close consistently with the model: w' ~ -8 alpha within [0.5, 1.5] (two snapshots, delta apart).
Scenarios: P positive (forward flow, tau <= Tw); N1 same system earlier (tau >= 2 Tw);
N2 time-reversed approach (roots separate from a gap-small state, w' > 0); N3 frozen roots (static close pair, no dynamics).
Run: python3 -I identify_experiment.py"""
import csv, os
import numpy as np
from numpy.polynomial import polynomial as Pl
OUT = os.path.dirname(os.path.abspath(__file__))
alpha = 0.5; NT = 2000; rng = np.random.default_rng(20261127)

def heat(c, s):
    out = np.zeros(len(c), complex); d = np.array(c, complex); m = 0; f = 1.0
    while len(d) > 0 and np.any(d != 0):
        out[:len(d)] += s**m / f * d
        d = Pl.polyder(d, 2) if len(d) > 2 else np.array([0j]); m += 1; f *= m
    return out
def roots_a(c0, t, a): return np.sort(np.roots(heat(c0, a*t)[::-1]).real)   # signed alpha
def real_ok(c0, t): return np.abs(np.roots(heat(c0, alpha*t)[::-1]).imag).max() < 1e-9
def first_collision(c0):
    lo = 0.0; hi = None
    for t in np.linspace(0, 5, 5001):
        if not real_ok(c0, t): hi = t; break
        lo = t
    for _ in range(80):
        mid = (lo+hi)/2; lo, hi = (mid, hi) if real_ok(c0, mid) else (lo, mid)
    return (lo+hi)/2

cases = {"E04": np.poly([-2,-1,1,2])[::-1], "N5_strong_env": np.poly([-3,-0.5,0.4,1.0,2.2])[::-1]}
sigmas = [1e-3, 1e-2, 5e-2]

def detect(obs_now, obs_prev, delta, sigma, Tw):
    """obs_*: (NT, n) sorted noisy roots. returns alert D1, alert D2, argmin pair index (D1)"""
    d = np.diff(obs_now, axis=1); w = d*d
    tauh = (w - 2*sigma**2)/(8*alpha)
    k = np.argmin(np.where(tauh > 0, tauh, np.inf), axis=1)
    valid = np.isfinite(np.min(np.where(tauh > 0, tauh, np.inf), axis=1))
    tmin = tauh[np.arange(len(k)), k]
    a1 = valid & (tmin < Tw)
    wp = (np.diff(obs_prev, axis=1)**2)[np.arange(len(k)), k]
    wn = w[np.arange(len(k)), k]
    ratio = ((wn - wp)/delta)/(-8*alpha)
    a2 = a1 & (ratio >= 0.5) & (ratio <= 1.5)
    return a1, a2, k

def noisy(s, sigma): return np.sort(s[None, :] + rng.normal(0, sigma, (NT, len(s))), axis=1)

rows = []
for name, c0 in cases.items():
    c0 = np.real_if_close(c0).astype(float); tc = first_collision(c0)
    Tw = 0.2*tc; delta = 0.05*tc
    sp = roots_a(c0, tc*(1-1e-6), alpha); gaps = np.diff(sp)
    true_pairs = set(np.where(gaps < gaps.min()*1.001)[0])     # E04: both mirror pairs
    frozen = roots_a(c0, tc*(1-0.05), alpha)                   # looks imminent, but static
    for sigma in sigmas:
        res = {"P": [[], [], []], "N1": [[], []], "N2": [[], []], "N3": [[], []]}
        for t in np.linspace(delta, tc*(1-1e-3), 140):
            tau = tc - t
            snow, sprev = roots_a(c0, t, alpha), roots_a(c0, t-delta, alpha)
            if tau <= Tw or tau >= 2*Tw:
                a1, a2, k = detect(noisy(snow, sigma), noisy(sprev, sigma), delta, sigma, Tw)
                if tau <= Tw:
                    res["P"][0].append(np.mean(a1)); res["P"][1].append(np.mean(a2))
                    res["P"][2].append(np.mean(a1 & np.isin(k, list(true_pairs))))
                else:
                    res["N1"][0].append(np.mean(a1)); res["N1"][1].append(np.mean(a2))
        # N2 time-reversed approach: the pair separates (w' > 0) from a state that is gap-small; only the hard region tau_now <= Tw
        ts_ = tc*(1-1e-3)
        for u in np.linspace(0.0, Tw, 140):
            tau_now = tc - ts_ + u
            bn, bp = roots_a(c0, ts_-u, alpha), roots_a(c0, min(ts_-u+delta, ts_), alpha)   # prev snapshot is the later forward state
            if u < 1e-12: continue
            a1, a2, _ = detect(noisy(bn, sigma), noisy(bp, sigma), delta, sigma, Tw)
            res["N2"][0].append(np.mean(a1)); res["N2"][1].append(np.mean(a2))
        a1, a2, _ = detect(noisy(frozen, sigma), noisy(frozen, sigma), delta, sigma, Tw)   # N3 static
        res["N3"][0].append(np.mean(a1)); res["N3"][1].append(np.mean(a2))
        m = lambda v: float(np.mean(v))
        rows.append([name, sigma, f"{Tw:.4f}", f"{m(res['P'][0]):.4f}", f"{m(res['P'][1]):.4f}", f"{m(res['P'][2]):.4f}",
                     f"{m(res['N1'][0]):.4f}", f"{m(res['N1'][1]):.4f}", f"{m(res['N2'][0]):.4f}", f"{m(res['N2'][1]):.4f}",
                     f"{m(res['N3'][0]):.4f}", f"{m(res['N3'][1]):.4f}"])
        print(rows[-1])
with open(os.path.join(OUT, "identification.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["case","sigma","T_warning","P_hit_D1","P_hit_D2","P_D1_correct_pair","N1_FA_D1","N1_FA_D2","N2_reversed_FA_D1","N2_reversed_FA_D2","N3_static_FA_D1","N3_static_FA_D2"])
    w.writerows(rows)
