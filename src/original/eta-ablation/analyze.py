"""Aggregate eta-ablation outputs. Statistical unit = independent system. Paired differences with bootstrap CI over systems.
Run: python3 -I analyze.py"""
import os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
OUT = os.path.dirname(os.path.abspath(__file__)); rng = np.random.default_rng(20261128); NB = 1000
C = pd.read_csv(os.path.join(OUT, "per_system_counts.csv"))
C["cfg"] = C.config + C.eta_max.map(lambda e: "" if pd.isna(e) else f"@{e:g}")
C["group"] = C.scenario.replace({"AF": "F", "BF": "F"})
with open(os.path.join(OUT, "calibration.json")) as fh: import json; CAL = json.load(fh)
EP = CAL["eta_max_primary"]; prim = {"A": "A", "B": f"B@{EP:g}", "C": "C", "D": f"D@{EP:g}"}
def metrics(g):
    r = {}
    r["hit"] = g.pos_hit.sum() / g.n_pos.sum() if g.n_pos.sum() else np.nan
    r["wrong_pair"] = g.pos_wrong.sum() / g.n_pos.sum() if g.n_pos.sum() else np.nan
    r["miss_none"] = g.pos_none.sum() / g.n_pos.sum() if g.n_pos.sum() else np.nan
    r["unc_pos"] = g.pos_unc.sum() / g.n_pos.sum() if g.n_pos.sum() else np.nan
    r["false_alarm"] = g.neg_fa.sum() / g.n_neg.sum() if g.n_neg.sum() else np.nan
    r["unc_neg"] = g.neg_unc.sum() / g.n_neg.sum() if g.n_neg.sum() else np.nan
    r["coverage"] = 1 - g.all_unc.sum() / g.n_all.sum()
    r["fallback_alert_frac"] = g.fallback_alerts.sum() / max(g.pos_hit.sum() + g.pos_wrong.sum() + g.neg_fa.sum(), 1)
    return pd.Series(r)
NUM = {"hit": ("pos_hit", "n_pos"), "wrong_pair": ("pos_wrong", "n_pos"), "false_alarm": ("neg_fa", "n_neg"), "unc_pos": ("pos_unc", "n_pos"), "unc_neg": ("neg_unc", "n_neg")}
def rate(a, metric):
    if metric == "coverage": return 1 - a["all_unc"].sum() / a["n_all"].sum()
    n, d = NUM[metric]; return a[n].sum() / a[d].sum() if a[d].sum() else np.nan
def boot_pair(frame, cfg1, cfg0, metric, keycols):
    """paired difference cfg1 - cfg0 over systems; bootstrap resamples systems (same indices for both configs)"""
    a = frame[frame.cfg == cfg1].set_index(keycols).sort_index(); b = frame[frame.cfg == cfg0].set_index(keycols).sort_index()
    ix = a.index.intersection(b.index); a, b = a.loc[ix], b.loc[ix]; n = len(a)
    cols = ["pos_hit", "pos_wrong", "pos_unc", "neg_fa", "neg_unc", "all_unc", "n_pos", "n_neg", "n_all"]
    A_, B_ = a[cols].to_numpy(float), b[cols].to_numpy(float); ci = {c: i for i, c in enumerate(cols)}
    def r(M, metric):
        if metric == "coverage": return 1 - M[:, ci["all_unc"]].sum() / M[:, ci["n_all"]].sum()
        nm, dn = NUM[metric]; den = M[:, ci[dn]].sum(); return M[:, ci[nm]].sum() / den if den else np.nan
    est = r(A_, metric) - r(B_, metric)
    if n < 2 or np.isnan(est): return est, np.nan, np.nan, n
    ds = np.array([r(A_[i], metric) - r(B_[i], metric) for i in (rng.integers(0, n, n) for _ in range(NB))])
    lo, hi = np.nanpercentile(ds, [2.5, 97.5]); return est, lo, hi, n
key = ["scenario", "N", "sigma", "p_miss", "system"]
cells = []
for (grp, sg, pm), g in C[C.cfg.isin(prim.values())].groupby(["group", "sigma", "p_miss"]):
    for name, cfg in prim.items():
        m = metrics(g[g.cfg == cfg]); m["group"] = grp; m["sigma"] = sg; m["p_miss"] = pm; m["detector"] = name; m["n_systems"] = g[g.cfg == cfg].groupby(key).ngroups; cells.append(m)
pd.DataFrame(cells).to_csv(os.path.join(OUT, "summary_group.csv"), index=False, float_format="%.4f")
pairs = [("B", "A"), ("C", "A"), ("D", "A"), ("D", "B"), ("D", "C")]
rows = []
for (grp, sg, pm), g in C[C.cfg.isin(prim.values())].groupby(["group", "sigma", "p_miss"]):
    for x, y in pairs:
        for metric in ("hit", "wrong_pair", "false_alarm", "unc_pos", "unc_neg", "coverage"):
            est, lo, hi, n = boot_pair(g, prim[x], prim[y], metric, key)
            if not np.isnan(est): rows.append(dict(group=grp, sigma=sg, p_miss=pm, comparison=f"{x}-{y}", metric=metric, diff=est, ci_lo=lo, ci_hi=hi, n_systems=n))
D = pd.DataFrame(rows); D.to_csv(os.path.join(OUT, "paired_differences.csv"), index=False, float_format="%.4f")
# eta_max sensitivity (B and D over the grid), pooled over A,B,C positives and negatives, p_miss = 0
sens = []
for cfg in sorted(C.cfg.unique()):
    for sg in (1e-3, 1e-2, 5e-2):
        g = C[(C.cfg == cfg) & (C.sigma == sg) & (C.p_miss == 0)]
        pos = g[g.group.isin(["A", "B", "C"])]; neg = g[g.group.isin(["D", "E1", "E2"])]
        early = g[g.group.isin(["A", "B", "C"])]
        sens.append(dict(config=cfg, sigma=sg, hit=pos.pos_hit.sum()/pos.n_pos.sum(), wrong_pair=pos.pos_wrong.sum()/pos.n_pos.sum(), unc_pos=pos.pos_unc.sum()/pos.n_pos.sum(),
                         fa_hard_neg=neg.neg_fa.sum()/neg.n_neg.sum(), fa_early_neg=early.neg_fa.sum()/early.n_neg.sum()))
pd.DataFrame(sens).to_csv(os.path.join(OUT, "eta_max_sensitivity.csv"), index=False, float_format="%.4f")
# E: pair-level coupling analysis, per-system statistics then mean and bootstrap CI over systems
E = pd.read_csv(os.path.join(OUT, "pair_level_E.csv.gz"))
def auc(score_pos_neg, label):   # pooled AUC of score for label
    r = rankdata(score_pos_neg); n1 = label.sum(); n0 = len(label) - n1
    return (r[label.astype(bool)].sum() - n1*(n1+1)/2) / (n1*n0)
erows = []
for (scn, sg), g in E.groupby(["scenario", "sigma"]):
    per = []
    for sysid, h in g.groupby(["N", "system"]):
        v = {}
        v["auc_eta"] = h.auc_eta.mean(); v["auc_G"] = h.auc_G.mean(); v["auc_closing"] = h.auc_closing.mean()
        v["auc_eta_Gmatched"] = h.auc_eta_Gmatched.mean(); v["auc_closing_Gmatched"] = h.auc_closing_Gmatched.mean()
        v["sp_eta_obs_vs_true"] = spearmanr(h.eta_obs, h.eta_true)[0] if len(h) > 5 else np.nan
        v["corr_relerr_vs_reQ"] = np.corrcoef(h.relerr_tau_iso_exact, h.reQ_true)[0, 1] if len(h) > 5 and h.reQ_true.std() > 0 else np.nan
        v["corr_relerr_vs_eta"] = np.corrcoef(h.relerr_tau_iso_exact, h.eta_true)[0, 1] if len(h) > 5 and h.eta_true.std() > 0 else np.nan
        ok = h[np.abs(h.reQ_true) > 1e-3]
        v["sign_agree_reQ"] = np.mean(np.sign(ok.relerr_tau_iso_exact) == -np.sign(ok.reQ_true)) if len(ok) else np.nan
        valid = (np.abs(h.relerr_tau_iso_exact) <= 0.1).astype(int).values
        v["auc_eta_predicts_twobody_validity"] = auc(-h.eta_true.values, valid) if 0 < valid.sum() < len(valid) else np.nan
        per.append(v)
    P = pd.DataFrame(per)
    for col in P.columns:
        x = P[col].dropna().values
        if len(x) < 2: continue
        bs = [rng.choice(x, len(x)).mean() for _ in range(NB)]
        erows.append(dict(scenario=scn, sigma=sg, statistic=col, mean=x.mean(), ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), n_systems=len(x)))
pd.DataFrame(erows).to_csv(os.path.join(OUT, "E_pair_level_summary.csv"), index=False, float_format="%.4f")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
print("PRIMARY eta_max =", EP)
S = pd.DataFrame(cells)
print(S[S.p_miss == 0].pivot_table(index=["group", "sigma"], columns="detector", values=["hit", "wrong_pair", "false_alarm", "unc_pos", "coverage"]).round(3).to_string())
print(S[S.group == "F"].pivot_table(index=["sigma", "p_miss"], columns="detector", values=["hit", "false_alarm", "unc_pos", "coverage"]).round(3).to_string())
print(D[(D.p_miss == 0) & D.group.isin(["B", "C"]) & D.metric.isin(["hit", "wrong_pair", "false_alarm", "unc_pos"])].round(3).to_string())
