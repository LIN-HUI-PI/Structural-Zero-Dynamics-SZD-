"""SZD eta: scale invariance and cancellation counterexamples. Run: python3 -I scale_invariance.py
Claim: q = d^2 A / 2 is invariant under s_k -> c s_k (c complex, nonzero), since d^2 -> c^2 d^2 and A -> c^-2 A.  Hence eta = |q| is invariant.
(Heat flow time scales as c^2; this claim is about positions only.)"""
import csv, importlib.util, os
import numpy as np
from scipy.optimize import brentq
OUT = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("bd", os.path.join(OUT, "..", "blind-collision-detection", "blind_detection.py"))
bd = importlib.util.module_from_spec(spec); spec.loader.exec_module(bd)
ALPHA = bd.ALPHA
def geom(z):
    n = len(z); iu, ju = np.triu_indices(n, 1); d = z[iu] - z[ju]
    Dm = z[:, None] - z[None, :]
    with np.errstate(divide="ignore", invalid="ignore"): inv = 1.0 / Dm
    inv[np.diag_indices(n)] = 0
    A = (inv @ inv.T)[iu, ju]; return iu, ju, d, A, d*d*A/2
rng = np.random.default_rng(20261128); lines = []; rows = []

# 1. exact invariance, random complex configurations
mx = 0.0
for trial in range(200):
    z = rng.normal(size=6) + 1j*rng.normal(size=6)
    q0 = geom(z)[4]
    for c in (0.1, 0.5, 2.0, 10.0, 1 + 2j, -3j, 0.01*np.exp(1j*1.1)):
        mx = max(mx, np.abs(geom(c*z)[4] - q0).max() / max(np.abs(q0).max(), 1e-300))
lines.append(f"1. max relative |q(cz)-q(z)| over 200 random complex 6-root configurations, 7 scale factors incl. complex: {mx:.2e}")

# 2. symmetric triple {-s,0,s}: adjacent pair (0,s): A = 1/((0+s)(s+s)) = 1/(2 s^2) -> q = 1/4 for every s
vals = []
for s in np.logspace(-3, 3, 7):
    z = np.array([-s, 0.0, s], complex); iu, ju, d, A, q = geom(z)
    k = [i for i in range(len(iu)) if {z[iu[i]].real, z[ju[i]].real} == {0.0, s}][0]
    vals.append(q[k].real)
lines.append("2. symmetric triple, adjacent pair q for s = 1e-3 ... 1e3: " + ", ".join(f"{v:.12f}" for v in vals) + "  (analytic 0.25)")

# 3. noise: fixed sigma vs sigma scaling with the configuration; pair (0.4, 1.0) of the 5-root example
z0 = np.array([-3, -0.5, 0.4, 1.0, 2.2], complex); pi, pj = 2, 3
M = 20000; sigma0 = 0.01
lines.append("3. eta_obs of the pair (0.4, 1.0) in {-3,-0.5,0.4,1.0,2.2}, 20000 noisy draws; true eta = %.4f" % abs(geom(z0)[4][[i for i in range(10) if (geom(z0)[0][i], geom(z0)[1][i]) == (pj, pi) or (geom(z0)[0][i], geom(z0)[1][i]) == (pi, pj)][0]]))
lines.append("   scale c | noise model | median eta_obs | 5% | 95%")
for c in (0.25, 0.5, 1.0, 2.0, 4.0):
    for name, sg in (("fixed sigma", sigma0), ("sigma ~ c", sigma0*c)):
        etas = np.empty(M)
        zc = c*z0
        for m in range(M):
            zn = zc + sg*(rng.standard_normal(5) + 1j*rng.standard_normal(5))
            iu, ju, d, A, q = geom(zn); k = [i for i in range(len(iu)) if (iu[i], ju[i]) == (pi, pj)][0]; etas[m] = abs(q[k])
        p5, p50, p95 = np.percentile(etas, [5, 50, 95])
        lines.append(f"   {c:5.2f} | {name:11s} | {p50:.4f} | {p5:.4f} | {p95:.4f}"); rows.append(["noise_scaling", c, name, p50, p5, p95])

# 4. cancellation counterexamples
lines.append("4. cancellation counterexamples (eta = 0 without an isolated colliding pair)")
# (i) pair with an intervening root: roots {-1,0,1,sqrt2}; pair (-1,1) has A = -1 + 1/(2-1) = 0
z = np.array([-1, 0, 1, np.sqrt(2)], complex); iu, ju, d, A, q = geom(z)
k = [i for i in range(len(iu)) if (iu[i], ju[i]) == (0, 2)][0]
c0 = np.poly(z.real)[::-1]; ev = bd.events(c0, ALPHA, 2.0)
lines.append(f"   (i) roots {{-1,0,1,sqrt2}}: pair (-1,1) q = {q[k]:.2e}, eta = {abs(q[k]):.2e}; tau_iso of that pair = {(d[k]**2).real/(8*ALPHA):.3f}; "
             f"first real-root collision at t = {ev[0][0]:.4f} between true index pair {sorted(ev[0][1])}; the pair (-1,1) is not adjacent and does not collide first.")
rows.append(["counterexample_i", abs(q[k]), ev[0][0]])
# (ii) adjacent pair with a complex-conjugate environment pair: A=0 for some imaginary part y
a, b, cx = -0.2, 0.2, 0.6
f = lambda y: (2*(1/((a-(cx+1j*y))*(b-(cx+1j*y)))).real)
y0 = brentq(f, 0.05, 3.0)
z = np.array([a, b, cx+1j*y0, cx-1j*y0]); iu, ju, d, A, q = geom(z)
k = [i for i in range(len(iu)) if (iu[i], ju[i]) == (0, 1)][0]
c0 = np.real_if_close(np.poly(z))[::-1].real; ev = bd.events(c0, ALPHA, 1.0)
t_true = ev[0][0] if ev else np.nan
tau_iso = (d[k]**2).real/(8*ALPHA)
lines.append(f"   (ii) real pair (-0.2,0.2) + complex pair 0.6 ± {y0:.4f}i: q = {q[k]:.2e} (eta ~ 0), tau_iso = {tau_iso:.5f}, true collision time = {t_true:.5f}, relative error of tau_iso = {(tau_iso-t_true)/t_true:+.3f}")
# eta along the flow for (ii)
for t in (0.0, 0.5*t_true, 0.9*t_true, 0.99*t_true):
    r = bd.roots_at(c0, t, ALPHA); rr, nr = bd.ordered(r)
    iu2, ju2, d2, A2, q2 = geom(rr); kk = [i for i in range(len(iu2)) if (iu2[i], ju2[i]) == (0, 1)][0]
    lines.append(f"       t = {t:.5f}: reals {rr[0].real:+.4f},{rr[1].real:+.4f}  q = {q2[kk]:+.4f}  eta = {abs(q2[kk]):.4f}")
    rows.append(["counterexample_ii_flow", t, q2[kk].real, q2[kk].imag])
open(os.path.join(OUT, "scale_invariance_report.txt"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
with open(os.path.join(OUT, "scale_invariance_results.csv"), "w", newline="") as fh:
    csv.writer(fh).writerows([["kind", "x1", "x2", "x3", "x4", "x5"]] + rows)
print("\n".join(lines))
