"""Two noisy estimates of the same quantity: dynamical (closing rate, 1-rho) and structural (Re q from one snapshot), for the colliding pair.
Noise-free: rho = 1 - mean_[t-delta,t] Re q.  Compare the sampling spread of the two channels at fixed sigma.  Run: python3 -I noise_channels.py"""
import importlib.util, os
import numpy as np
OUT = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location("ab", os.path.join(OUT, "eta_ablation.py")); ab = importlib.util.module_from_spec(sp); sp.loader.exec_module(ab)
bd = ab.bd; ALPHA, D = bd.ALPHA, bd.DELTA; rng = np.random.default_rng(20261128)
c0 = np.poly([-3, -0.5, 0.4, 1.0, 2.2])[::-1].astype(float); pi, pj = 2, 3
lines = ["pair (0.4, 1.0) in {-3,-0.5,0.4,1.0,2.2}; M = 20000 draws; complex isotropic noise sigma per component",
         "t | tau_true | sigma | true Re q(t) | std of structural estimate Re q_obs | true (1-rho) | std of dynamical estimate (1-rho_obs)"]
for t in (0.04, 0.06, 0.08):
    z1, _ = bd.ordered(bd.roots_at(c0, t, ALPHA)); z0, _ = bd.ordered(bd.roots_at(c0, t - D, ALPHA)); tc = 0.103802
    g = ab.pair_geometry(z1); k = [i for i in range(len(g[0])) if (g[0][i], g[1][i]) == (pi, pj)][0]; qt = (g[2]**2*g[3]/2)[k].real
    for sg in (1e-3, 1e-2, 3e-2):
        qs = np.empty(20000); dr = np.empty(20000)
        for m in range(20000):
            n1 = z1 + sg*(rng.standard_normal(5) + 1j*rng.standard_normal(5)); n0 = z0 + sg*(rng.standard_normal(5) + 1j*rng.standard_normal(5))
            gg = ab.pair_geometry(n1); qs[m] = (gg[2][k]**2*gg[3][k]/2).real
            W1 = (gg[2][k]**2).real; g0 = ab.pair_geometry(n0); W0 = (g0[2][k]**2).real
            dr[m] = 1 - (W1 - W0)/(-8*ALPHA*D)       # = 1 - rho_obs ; here 1-rho_obs = 1 + (W1-W0)/(8 alpha delta)
            dr[m] = (W1 - W0)/(8*ALPHA*D) + 1 - 0      # 1 - rho_obs with rho_obs=(W1-W0)/(-8 alpha delta)
        W1t = (g[2][k]**2).real; W0t = (ab.pair_geometry(z0)[2][k]**2).real; dyn_true = 1 + (W1t - W0t)/(8*ALPHA*D)
        lines.append(f"{t:.2f} | {tc-t:.4f} | {sg:g} | {qt:+.4f} | {qs.std():.4f} (mean {qs.mean():+.4f}) | {dyn_true:+.4f} | {dr.std():.4f} (mean {dr.mean():+.4f})")
open(os.path.join(OUT, "noise_channels.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
