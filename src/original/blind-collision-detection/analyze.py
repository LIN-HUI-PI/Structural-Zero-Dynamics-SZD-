"""Aggregate windows_raw.csv.gz into summary tables and a figure. Run: python3 -I analyze.py"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = os.path.dirname(os.path.abspath(__file__)); TW = 0.06
df = pd.read_csv(os.path.join(OUT, "windows_raw.csv.gz"))
DET = ["dist", "noeta", "full"]
rows = []; ev_rows = []
keys = ["scenario", "N", "sigma", "p_miss"]
for k, g in df.groupby(keys):
    pos = g[g.label == "pos"]; neg = g[g.label == "neg"]
    for d in DET:
        o = f"{d}_out"; po = f"{d}_pair_ok"; te = f"{d}_tau_est"
        r = dict(zip(keys, k)); r["detector"] = d; r["n_pos"] = len(pos); r["n_neg"] = len(neg)
        if len(pos):
            r["hit"] = ((pos[o] == 2) & (pos[po] == 1)).mean(); r["wrong_pair"] = ((pos[o] == 2) & (pos[po] == 0)).mean()
            r["miss_none"] = (pos[o] == 0).mean(); r["uncertain_pos"] = (pos[o] == 1).mean()
            al = pos[(pos[o] == 2) & (pos[po] == 1)]
            r["pair_acc_given_alert"] = ((pos[o] == 2) & (pos[po] == 1)).sum() / max(((pos[o] == 2)).sum(), 1)
            r["median_abs_rel_tau_err"] = float(np.median(np.abs(al[te] - al.tau_next) / al.tau_next)) if len(al) else np.nan
            # event level: event id = trial + absolute event time
            p2 = pos.assign(ev=(pos.t + pos.tau_next).round(4)); good = p2[(p2[o] == 2) & (p2[po] == 1)]
            evs = p2.groupby(["system", "trial", "ev"]).size().index
            first = good.groupby(["system", "trial", "ev"]).tau_next.max()      # largest remaining time at a correct alert = lead
            r["event_detect_rate"] = len(first) / len(evs); r["median_lead_over_Tw"] = float(first.median() / TW) if len(first) else np.nan
        if len(neg):
            r["false_alarm"] = (neg[o] == 2).mean(); r["uncertain_neg"] = (neg[o] == 1).mean()
        rows.append(r)
S = pd.DataFrame(rows); S.to_csv(os.path.join(OUT, "summary_by_scenario.csv"), index=False, float_format="%.4f")
# coarse groups
def grp(s):
    return {"AF": "F", "BF": "F"}.get(s, s)
df["group"] = df.scenario.map(grp)
G = []
for k, g in df.groupby(["group", "sigma", "p_miss"]):
    pos = g[g.label == "pos"]; neg = g[g.label == "neg"]
    for d in DET:
        o = f"{d}_out"; po = f"{d}_pair_ok"
        G.append(dict(group=k[0], sigma=k[1], p_miss=k[2], detector=d, n_pos=len(pos), n_neg=len(neg),
                      hit=((pos[o] == 2) & (pos[po] == 1)).mean() if len(pos) else np.nan,
                      wrong_pair=((pos[o] == 2) & (pos[po] == 0)).mean() if len(pos) else np.nan,
                      miss_none=(pos[o] == 0).mean() if len(pos) else np.nan,
                      unc_pos=(pos[o] == 1).mean() if len(pos) else np.nan,
                      false_alarm=(neg[o] == 2).mean() if len(neg) else np.nan, unc_neg=(neg[o] == 1).mean() if len(neg) else np.nan))
GG = pd.DataFrame(G); GG.to_csv(os.path.join(OUT, "summary_by_group.csv"), index=False, float_format="%.4f")
# failure cases: false alarms and misses of the full detector
fa = df[(df.label == "neg") & (df.full_out == 2)].head(100); fa = fa.assign(kind="false_alarm_full")
ms = df[(df.label == "pos") & (df.full_out == 0)].head(100); ms = ms.assign(kind="miss_full")
wp = df[(df.label == "pos") & (df.full_out == 2) & (df.full_pair_ok == 0)].head(100); wp = wp.assign(kind="wrong_pair_full")
pd.concat([fa, ms, wp]).to_csv(os.path.join(OUT, "failure_cases.csv"), index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(GG[GG.p_miss == 0].pivot_table(index=["group", "sigma"], columns="detector", values=["hit", "false_alarm", "unc_pos", "unc_neg"]).round(3).to_string())
print(GG[GG.group == "F"].pivot_table(index=["sigma", "p_miss"], columns="detector", values=["hit", "false_alarm", "unc_pos", "unc_neg"]).round(3).to_string())
# figure: hit rate on positive groups and false-alarm on negative groups, three detectors, sigma 1e-2 and 5e-2
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); w = 0.25
for si, sg in enumerate((1e-2, 5e-2)):
    pass
pos_groups = ["A", "B", "C"]; neg_groups = ["D", "E1", "E2"]
for axi, (groups, col, title) in enumerate(((pos_groups, "hit", "hit rate (positives)"), (neg_groups, "false_alarm", "false-alarm rate (true negatives)"))):
    x = np.arange(len(groups) * 2); labels = []
    for gi, gname in enumerate(groups):
        for si, sg in enumerate((1e-2, 5e-2)):
            labels.append(f"{gname}\nσ={sg:g}")
    for di, d in enumerate(DET):
        vals = [GG[(GG.group == gname) & (GG.sigma == sg) & (GG.detector == d) & (GG.p_miss == 0)][col].mean() for gname in groups for sg in (1e-2, 5e-2)]
        ax[axi].bar(x + (di - 1) * 0.27, vals, 0.27, label=d)
    ax[axi].set_xticks(x); ax[axi].set_xticklabels(labels, fontsize=7); ax[axi].set_title(title); ax[axi].set_ylim(0, 1.05)
ax[0].legend(fontsize=8); plt.tight_layout(); plt.savefig(os.path.join(OUT, "blind_detection_summary.png"), dpi=130)
