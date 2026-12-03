"""Noise-free check of  rho = (W(t) - W(t-delta)) / (-8 alpha delta) = mean over [t-delta, t] of (1 - Re q)  for every root pair, W = Re d^2.
Follows from d(d^2)/dt = -8 alpha (1 - q).  Run: python3 -I identity_check.py"""
import importlib.util, os
import numpy as np
OUT = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location("ab", os.path.join(OUT, "eta_ablation.py")); ab = importlib.util.module_from_spec(sp); sp.loader.exec_module(ab)
bd = ab.bd; ALPHA = bd.ALPHA; D = bd.DELTA
lines = []
for name, roots, t in (("N5_strong_env", [-3, -0.5, 0.4, 1.0, 2.2], 0.07), ("E04", [-2, -1, 1, 2], 0.2), ("N6", [-2.6, -1.5, -0.4, 0.5, 1.7, 3.0], 0.05)):
    c0 = np.poly(roots)[::-1].astype(float)
    def state(s): z, _ = bd.ordered(bd.roots_at(c0, s, ALPHA)); return z
    z1, z0 = state(t), state(t - D)
    assert np.abs(z1.imag).max() < 1e-6 and np.abs(z0.imag).max() < 1e-6
    iu, ju, d1, A1, q1 = ab.pair_geometry(z1)[0], ab.pair_geometry(z1)[1], *[ab.pair_geometry(z1)[i] for i in (2, 3)], None
    q = lambda z: (lambda g: g[2]*g[2]*g[3]/2)(ab.pair_geometry(z))
    W1 = (ab.pair_geometry(z1)[2]**2).real; W0 = (ab.pair_geometry(z0)[2]**2).real
    rho = (W1 - W0)/(-8*ALPHA*D)
    ss = np.linspace(t - D, t, 401); qm = np.mean([q(state(s)).real for s in ss], axis=0)      # trapezoid-like mean
    # trapezoid exactly
    qs = np.array([q(state(s)).real for s in ss]); qint = np.trapezoid(qs, ss, axis=0)/D
    err = np.abs(rho - (1 - qint)).max(); inst = np.abs(rho - (1 - q(z1).real)).max()
    lines.append(f"{name}: {len(rho)} pairs; max |rho - (1 - mean Re q over [t-delta,t])| = {err:.2e}; max |rho - (1 - Re q(t))| = {inst:.2e}")
open(os.path.join(OUT, "identity_check.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
