"""Frontier comparison: coupling gates (B: |q|, R: |Re q|) vs the distance+speed threshold frontier (A grid). Statistical unit: system. Run: python3 -I frontier_analysis.py"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = os.path.dirname(os.path.abspath(__file__)); rng = np.random.default_rng(20261128); NB = 1000
F = pd.read_csv(os.path.join(OUT, "frontier_per_system.csv"))
F["cfg"] = F.config + "|" + F.gmin.astype(str) + "|" + F.band_lo.astype(str) + "-" + F.band_hi.astype(str) + "|" + F.eta_max.fillna(-1).astype(str)
rows = []; fig, axs = plt.subplots(1, 2, figsize=(11, 4.3))
for ax, sg in zip(axs, (1e-3, 1e-2)):
    G = F[(F.sigma == sg) & F.scenario.isin(["A", "B", "C"])]
    cfgs = G.cfg.unique(); sysid = G.groupby(["scenario", "N", "system"]).ngroups
    keys = G.groupby(["scenario", "N", "system"]).ngroup() if False else None
    piv = {c: G[G.cfg == c].sort_values(["scenario", "N", "system"]) for c in cfgs}
    npos = piv[cfgs[0]].n_pos.to_numpy(float); nneg = piv[cfgs[0]].n_neg.to_numpy(float)
    H = {c: piv[c].pos_hit.to_numpy(float) for c in cfgs}; X = {c: piv[c].neg_fa.to_numpy(float) for c in cfgs}
    def pt(c, idx): return H[c][idx].sum()/npos[idx].sum(), X[c][idx].sum()/nneg[idx].sum()
    allidx = np.arange(len(npos))
    Acfgs = [c for c in cfgs if c.startswith("A")]; others = [c for c in cfgs if not c.startswith("A")]
    def adv(c, idx):
        h, f = pt(c, idx); best = max([pt(a, idx)[0] for a in Acfgs if pt(a, idx)[1] <= f + 1e-12], default=np.nan); return h, f, best
    for c in others:
        h, f, best = adv(c, allidx); ds = []
        for _ in range(NB):
            idx = rng.integers(0, len(allidx), len(allidx)); hb, fb, bb = adv(c, idx); ds.append(hb - bb)
        ds = np.array(ds); rows.append(dict(sigma=sg, config=c, hit=h, fa_early=f, best_A_hit_at_or_below_fa=best, advantage=h-best if not np.isnan(best) else np.nan,
                                            ci_lo=np.nanpercentile(ds, 2.5) if np.isfinite(ds).any() else np.nan, ci_hi=np.nanpercentile(ds, 97.5) if np.isfinite(ds).any() else np.nan, frac_boot_undefined=float(np.mean(~np.isfinite(ds)))))
    ax.scatter(*zip(*[pt(a, allidx)[::-1] for a in Acfgs]), c="gray", label="A grid (distance+speed)")
    for pre, col in (("B", "tab:red"), ("R", "tab:blue")):
        cs = [c for c in others if c.startswith(pre)]; pts = [pt(c, allidx)[::-1] for c in cs]
        ax.plot(*zip(*pts), "-o", c=col, label={"B": "B: |q| gate", "R": "R: |Re q| gate"}[pre])
    ax.set_xlabel("false-alarm rate (early negatives, A+B+C)"); ax.set_ylabel("hit rate"); ax.set_title(f"sigma = {sg:g}"); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(os.path.join(OUT, "frontier.png"), dpi=130)
R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "frontier_summary.csv"), index=False, float_format="%.4f")
pd.set_option("display.width", 250); print(R.round(3).to_string())
A = F[F.config == "A"]
