"""SZD baseline validation. Spec: SZD_Core_Spec_v0.1.md. Run: python3 -I validate.py  (writes results.csv, n4_checks.csv, szd_validation.png next to this file)."""
import csv, os
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy.polynomial import polynomial as Pl

OUT = os.path.dirname(os.path.abspath(__file__))
alpha, beta0, delta0, lam0 = 0.5, 0.4, 0.0, 1.0
tc = lam0 / (2 * alpha); xc = delta0 + beta0 * tc
dt, tmax = 1e-3, 2.5

# ---- N=2: integrate the coefficient ODE of P=z^2+a1 z+a0 under P_t = alpha P'' - beta P'  (RK4)
def f(y):
    a1, a0 = y
    return np.array([-2 * beta0, 2 * alpha - beta0 * a1])
n = int(round(tmax / dt)) + 1
ts = np.arange(n) * dt
y = np.array([-2 * delta0, delta0**2 - lam0])
Y = np.empty((n, 2))
for i in range(n):
    Y[i] = y
    k1 = f(y); k2 = f(y + dt/2*k1); k3 = f(y + dt/2*k2); k4 = f(y + dt*k3)
    y = y + dt/6*(k1 + 2*k2 + 2*k3 + k4)

d_ex = delta0 + beta0 * ts
lam_ex = lam0 - 2 * alpha * ts
A_ex = np.stack([-2 * d_ex, d_ex**2 - lam_ex], 1)           # exact coefficients
r_num = np.array([np.roots([1, a1, a0]) for a1, a0 in Y])    # numpy.roots on integrated coefficients
r_ex = np.stack([d_ex - np.sqrt(lam_ex + 0j), d_ex + np.sqrt(lam_ex + 0j)], 1)

# root pairing: minimum-cost assignment over the two permutations (sorting is ambiguous at/after collision)
c_id = np.abs(r_num - r_ex).max(1)
c_sw = np.abs(r_num - r_ex[:, ::-1]).max(1)
root_err = np.minimum(c_id, c_sw)
coef_err = np.abs(Y - A_ex).max(1)
centroid_err = np.abs(r_num.mean(1) - d_ex)

with open(os.path.join(OUT, "results.csv"), "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["t", "a1_num", "a0_num", "a1_exact", "a0_exact", "coef_err",
                "z1_num_re", "z1_num_im", "z2_num_re", "z2_num_im",
                "z1_exact_re", "z1_exact_im", "z2_exact_re", "z2_exact_im",
                "root_err_matched", "centroid_err"])
    for i in range(n):
        w.writerow([f"{ts[i]:.6f}", *(f"{v:.17e}" for v in (*Y[i], *A_ex[i], coef_err[i])),
                    *(f"{v:.17e}" for v in (r_num[i,0].real, r_num[i,0].imag, r_num[i,1].real, r_num[i,1].imag,
                                           r_ex[i,0].real, r_ex[i,0].imag, r_ex[i,1].real, r_ex[i,1].imag)),
                    f"{root_err[i]:.17e}", f"{centroid_err[i]:.17e}"])

m_after = ts > tc + 1e-6
x = r_num[m_after].real.mean(1); yy = np.abs(r_num[m_after].imag).max(1)
parab_err = np.abs(x - xc - beta0 * yy**2 / (2 * alpha)).max()
near = np.abs(ts - tc) < 1e-2
far = np.abs(ts - tc) > 0.2
sens = {
    "max_coef_err_all": coef_err.max(),
    "max_root_err_all": root_err.max(),
    "max_root_err_far(|t-tc|>0.2)": root_err[far].max(),
    "max_root_err_near(|t-tc|<1e-2)": root_err[near].max(),
    "max_coef_err_near": coef_err[near].max(),
    "root_err/sqrt(coef_err) near": (root_err[near] / np.sqrt(np.maximum(coef_err[near], 1e-300))).max(),
    "max_centroid_err": centroid_err.max(),
    "parabola_err": parab_err,
}
# gap law, evaluated off-grid from exact coefficients
gap = {}
for tau in (1e-2, 1e-4, 1e-6):
    t = tc - tau; dd = beta0 * t; lam = lam0 - 2*alpha*t
    r = np.roots([1, -2*dd, dd*dd - lam]); gap[tau] = abs(r[0]-r[1]) / np.sqrt(tau)

# ---- N=4 model: P0 = z^4 - 5 z^2 + 4 = (z^2+1)(z^2-4)... E04 numbering kept; closed form of spec sec. 1
def heat(c, s):
    out = np.zeros(len(c), complex); d = np.array(c, complex); m = 0; fct = 1.0
    while len(d) > 0 and np.any(d != 0):
        out[:len(d)] += s**m / fct * d
        d = Pl.polyder(d, 2) if len(d) > 2 else np.array([0j]); m += 1; fct *= m
    return out
P0 = np.array([4, 0, -5, 0, 1.0])
a4, b4 = 0.7, 0.3
def roots4(t): return np.roots(heat(P0, a4 * t)[::-1]) + b4 * t     # translation by B(t)=b4*t
def match(u, v):
    """greedy-free exact assignment for 4 roots: brute force permutations"""
    import itertools
    best = min(itertools.permutations(range(4)), key=lambda p: np.abs(u - v[list(p)]).max())
    return v[list(best)]
rows = []
for t in (0.0, 0.01, 0.05, 0.10, 0.20):
    s = roots4(t)
    cpoly = heat(P0, a4 * t)
    resid = max(abs(np.polyval(cpoly[::-1], z - b4 * t)) for z in s)
    h = 1e-6
    sp, sm = roots4(t + h), roots4(t - h)
    sp = match(s, sp); sm = match(s, sm)
    fd = (sp - sm) / (2 * h)
    ode = np.array([b4 - 2 * a4 * sum(1 / (s[k] - s[j]) for j in range(4) if j != k) for k in range(4)])
    gaps = [abs(s[i]-s[j]) for i in range(4) for j in range(i)]
    rows.append((t, resid, np.abs(fd - ode).max(), min(gaps)))
with open(os.path.join(OUT, "n4_checks.csv"), "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["t", "closed_form_residual", "rootODE_vs_finite_diff_max", "min_pair_gap"])
    for r in rows: w.writerow([f"{r[0]:.3f}", f"{r[1]:.6e}", f"{r[2]:.6e}", f"{r[3]:.6e}"])
thr = ((-10 + np.sqrt(46)) / 24, (-10 - np.sqrt(46)) / 24)

# ---- figure
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].plot(ts, r_num.real, lw=1); ax[0].axvline(tc, ls=":", c="k")
ax[0].set_title("Re(roots) vs t"); ax[0].set_xlabel("t")
ax[1].plot(r_num.real, r_num.imag, lw=1); ax[1].plot(xc, 0, "ro")
ax[1].set_title("Root trajectories"); ax[1].set_xlabel("Re"); ax[1].set_ylabel("Im")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "szd_validation.png"), dpi=130)

print("N=2 sensitivity/error summary:")
for k, v in sens.items(): print(f"  {k}: {v:.3e}")
print("gap law |d|/sqrt(tau) (predicted %.6f):" % np.sqrt(8*alpha), {k: round(v, 9) for k, v in gap.items()})
print("N=4:"); [print("  t=%.2f resid=%.2e ODEvsFD=%.2e min_gap=%.3f" % r) for r in rows]
print("E04 thresholds:", thr)
