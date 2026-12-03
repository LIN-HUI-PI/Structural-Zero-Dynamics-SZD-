"""Compare primary A–D rates with independent system bootstrap on both sides."""
from collections import defaultdict
import csv
import json
from pathlib import Path

import numpy as np
from run import METRICS, csv_write

REF = dict(hit="pos_hit", wrong_pair="pos_wrong", unc_pos="pos_unc", miss="pos_none",
           false_alarm="neg_fa", unc_neg="neg_unc")
CI_NAMES = ["estimate", "ci_low", "ci_high", "valid_resamples"]
KEY_NAMES = ["scenario", "sigma", "p_miss", "detector", "metric"]
GROUP_NAMES = KEY_NAMES[:3]
PAIRS = (("A","B"),("C","D"),("A","C"),("B","D"))

def load(path, baseline):
    groups = defaultdict(lambda: defaultdict(list))
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            det = r["config" if baseline else "detector"]
            key = (r["scenario"], float(r["sigma"]), float(r["p_miss"]), det)
            counts = [int(r[REF[m] if baseline else m]) for m in METRICS]
            if baseline:
                counts += [int(r["pos_hit"])+int(r["pos_wrong"])+int(r["neg_fa"]),
                           0, int(r["fallback_alerts"])]
            else:
                counts += [int(r[m]) for m in ("alerts","small_q_alerts","invalid_q_alerts")]
            groups[key][int(r["N"])].append([int(r["n_pos"]), int(r["n_neg"]), *counts])
    return groups

def rate(num,den):
    return np.divide(num,den,where=den>0,out=np.full(np.broadcast(num,den).shape,np.nan))

def summarize(groups, seed, baseline):
    result = {}
    for key, strata in sorted(groups.items()):
        point_totals = np.zeros(11, int)
        totals = np.zeros((2000,11), int)
        rng = np.random.default_rng(seed)
        for _, rows in sorted(strata.items()):
            a = np.array(rows)
            point_totals += a.sum(axis=0)
            ids = rng.integers(len(a),size=(2000,len(a)))
            totals += a[ids].sum(axis=1)
        def rates(a):
            den = a[..., [0,0,0,0,1,1,8,8,8]]
            num = a[...,2:].copy()
            num = np.concatenate([num[...,:6],num[...,7:9],num[...,7:9].sum(axis=-1,keepdims=True)],axis=-1)
            return rate(num,den)
        point, draws = rates(point_totals), rates(totals)
        fields = METRICS + ([] if baseline else ["small_q_fallback_per_alert"]) + ["invalid_q_fallback_per_alert"]
        indices = range(8) if not baseline else (*range(6),7)
        if not baseline:
            fields.append("any_fallback_per_alert")
            indices = range(9)
        for m, i in zip(fields,indices,strict=True):
            v = draws[:,i]
            v = v[np.isfinite(v)]
            if np.isfinite(point[i]):
                lo,hi = np.percentile(v,[2.5,97.5])
                result[(*key,m)] = (float(point[i]),float(lo),float(hi),len(v))
    return result

def direction(delta):
    return 0 if abs(delta)<=1e-12 else (1 if delta>0 else -1)

def main():
    out = Path("outputs")
    original = summarize(load(Path("baseline_counts.csv"),True),4031204,True)
    independent = summarize(load(out/"per_system_independent.csv",False),4031203,False)
    for name, data in (("original_metrics",original),("independent_metrics",independent)):
        csv_write(out/f"{name}.csv",KEY_NAMES+CI_NAMES,((*k,*v) for k,v in sorted(data.items())))
    comparison = []
    for key in sorted(set(original)&set(independent)):
        if key[-1] not in METRICS:
            continue
        a, alo, ahi, _ = original[key]
        b, blo, bhi, _ = independent[key]
        comparison.append((*key,a,alo,ahi,b,blo,bhi,b-a,
                           alo<=b<=ahi,blo<=a<=bhi,max(alo,blo)<=min(ahi,bhi)))
    csv_write(out/"cross_compare.csv", KEY_NAMES+["original","original_ci_low","original_ci_high","independent",
              "independent_ci_low","independent_ci_high","difference","independent_in_original_ci",
              "original_in_independent_ci","ci_overlap"],comparison)
    groups = sorted({key[:3] for key in original})
    deltas = []
    for group,(source,destination),metric in ((g,p,m) for g in groups for p in PAIRS for m in METRICS):
        a, b = (*group, source, metric), (*group, destination, metric)
        if not all(k in d for k in (a,b) for d in (original,independent)):
            continue
        delta_original = original[b][0] - original[a][0]
        delta_independent = independent[b][0] - independent[a][0]
        deltas.append((*group,f"{source}→{destination}",metric,delta_original,delta_independent,
                       direction(delta_original),direction(delta_independent),
                       direction(delta_original)==direction(delta_independent)))
    csv_write(out/"direction_compare.csv",GROUP_NAMES+["transition","metric","original_delta","independent_delta",
              "original_sign","independent_sign","direction_matches"],deltas)
    report = dict(compared_rates=len(comparison), ci_overlap=sum(r[-1] for r in comparison),
                  independent_inside_original_ci=sum(r[-3] for r in comparison),
                  original_inside_independent_ci=sum(r[-2] for r in comparison),
                  directions=len(deltas), direction_agreement=sum(r[-1] for r in deltas),
                  opposite_nonzero=sum(r[-3]*r[-2]==-1 for r in deltas),
                  zero_vs_nonzero=sum(r[-3]!=r[-2] and r[-3]*r[-2]==0 for r in deltas))
    (out/"comparison_summary.json").write_text(json.dumps(report,indent=2)+"\n")

if __name__ == "__main__":
    main()
