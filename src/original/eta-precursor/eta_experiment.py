"""SZD environmental-coupling ratio eta(t) = |d^2 A|/2 along heat flow, and its relation to two-body collision-time prediction.
Spec sec. 6-7: d' = -4a/d + 2a d A ; w=d^2 : w' = -8a + 4a A w.  Run: python3 -I eta_experiment.py"""
import csv, os
import numpy as np
from numpy.polynomial import polynomial as Pl
OUT = os.path.dirname(os.path.abspath(__file__))
alpha = 0.5   # beta = 0 (drift does not enter d or A)

def heat(c, s):
    out = np.zeros(len(c), complex); d = np.array(c, complex); m = 0; f = 1.0
    while len(d) > 0 and np.any(d != 0):
        out[:len(d)] += s**m / f * d
        d = Pl.polyder(d, 2) if len(d) > 2 else np.array([0j]); m += 1; f *= m
    return out
def roots_at(c0, t):
    return np.roots(heat(c0, alpha * t)[::-1])
def all_real(c0, t, tol=1e-9):
    return np.abs(roots_at(c0, t).imag).max() < tol

def first_collision(c0, tmax=5.0):
    lo, hi = 0.0, None
    for t in np.linspace(0, tmax, 5001):
        if not all_real(c0, t): hi = t; break
        lo = t
    if hi is None: return None
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if all_real(c0, mid) else (lo, mid)
    return (lo + hi) / 2

cases = {
 "E04_pair(1,2)_env(-1,-2)": np.poly([-2, -1, 1, 2])[::-1],
 "N5_strong_env": np.poly([-3, -0.5, 0.4, 1.0, 2.2])[::-1],
 "N4_weak_env": np.poly([-6, 0.0, 0.8, 7])[::-1],
}
summary = []
rows_all = []
for name, c0 in cases.items():
    c0 = np.real_if_close(c0).astype(float)
    tc = first_collision(c0)
    ts_probe = tc * (1 - 1e-6)
    sp = np.sort(roots_at(c0, ts_probe).real)
    gaps = np.diff(sp); k = int(np.argmin(gaps))          # colliding pair = smallest gap just before tc
    ts = np.linspace(0, tc * (1 - 1e-4), 400)
    for t in ts:
        s = np.sort(roots_at(c0, t).real)
        s1, s2 = s[k + 1], s[k]
        d = s1 - s2
        others = [x for i, x in enumerate(s) if i not in (k, k + 1)]
        A = sum(1 / ((s1 - x) * (s2 - x)) for x in others)
        w = d * d; eta = abs(w * A) / 2
        tau_true = tc - t
        tau_iso = w / (8 * alpha)
        arg = 1 - A * w / 2
        tau_cor = -np.log(arg) / (4 * alpha * A) if abs(A) > 1e-14 and arg > 0 else float("nan")
        rows_all.append([name, f"{t:.6f}", f"{tc:.10f}", f"{d:.10e}", f"{A:.10e}", f"{eta:.10e}",
                         f"{tau_true:.10e}", f"{tau_iso:.10e}", f"{tau_cor:.10e}"])
    # summary at lead-time fractions
    for frac in (0.5, 0.2, 0.05):
        t = tc * (1 - frac) if False else tc - frac * tc
        s = np.sort(roots_at(c0, t).real); s1, s2 = s[k+1], s[k]; d = s1-s2
        others = [x for i, x in enumerate(s) if i not in (k, k+1)]
        A = sum(1/((s1-x)*(s2-x)) for x in others); w = d*d; eta = abs(w*A)/2
        tau_true = tc - t; tau_iso = w/(8*alpha); arg = 1 - A*w/2
        tau_cor = -np.log(arg)/(4*alpha*A) if arg > 0 else float("nan")
        summary.append((name, frac, t, eta, (tau_iso-tau_true)/tau_true, (tau_cor-tau_true)/tau_true))
    print(name, "t_c=%.6f" % tc, "colliding pair roots at tc:", sp[k], sp[k+1])

with open(os.path.join(OUT, "eta_results.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["case", "t", "t_c", "d", "A", "eta", "tau_true", "tau_isolated", "tau_corrected_frozenA"]); w.writerows(rows_all)
with open(os.path.join(OUT, "eta_summary.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["case", "frac_of_tc_remaining", "t", "eta", "rel_err_isolated", "rel_err_corrected"])
    for r in summary: w.writerow([r[0], r[1], f"{r[2]:.6f}", f"{r[3]:.4e}", f"{r[4]:.4e}", f"{r[5]:.4e}"])
print("case | remaining frac | eta | rel.err isolated | rel.err frozen-A corrected")
for r in summary: print(f"{r[0]:28s} {r[1]:5.2f} eta={r[3]:.3e} iso={r[4]:+.3e} cor={r[5]:+.3e}")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
import itertools
for name in cases:
    R = [r for r in rows_all if r[0] == name]
    tt = np.array([float(r[1]) for r in R]); tcv = float(R[0][2])
    ax[0].semilogy(tt/tcv, [float(r[5]) for r in R], label=name)
    tau_true = np.array([float(r[6]) for r in R]); iso = np.array([float(r[7]) for r in R])
    ax[1].semilogy(tau_true/tcv, np.abs(iso-tau_true)/tau_true + 1e-18, label=name)
ax[0].set_xlabel("t / t_c"); ax[0].set_ylabel("eta"); ax[0].legend(fontsize=7); ax[0].set_title("eta(t)")
ax[1].set_xlabel("remaining time / t_c"); ax[1].set_ylabel("rel. error of isolated t_c prediction"); ax[1].set_title("two-body prediction error")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "eta_precursor.png"), dpi=130)
