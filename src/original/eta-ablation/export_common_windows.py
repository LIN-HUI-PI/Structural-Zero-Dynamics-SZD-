"""Export the exact observation windows of R4-F cells (scenario B, N=4,6,8, sigma=0.05, p_miss=0; phase 2; nsys=12, ntr=8).
RNG consumption replicates eta_ablation.run_task exactly (same SeedSequence, same draw order); thresholds untouched.
Outputs (common_windows/): observations.jsonl.gz (no truth), truth.jsonl.gz, outputs.jsonl.gz (Claude detector A-D under 4 bands), README.md
Run: python3 -I export_common_windows.py
"""
import gzip, json, os, sys, zlib, importlib.util
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0]]
sp = importlib.util.spec_from_file_location("eta_ablation", os.path.join(D, "eta_ablation.py"))
ea = importlib.util.module_from_spec(sp); sys.modules["eta_ablation"] = ea; sp.loader.exec_module(ea)
bd = ea.bd; DT, DELTA, TW = ea.DT, ea.DELTA, ea.TW
BANDS = [(0.5, 1.5), (0.1, 2.0), (0.3, 2.0), (0.7, 1.3)]
VARS = [("A", 0), ("B", 0.2), ("C", 0), ("D", 0.2)]
SIGMA, PMISS, NSYS, NTR, PHASE, SCN = 0.05, 0.0, 12, 8, 2, "B"
os.makedirs(os.path.join(D, "common_windows"), exist_ok=True)
fo = gzip.open(os.path.join(D, "common_windows", "observations.jsonl.gz"), "wt")
ft = gzip.open(os.path.join(D, "common_windows", "truth.jsonl.gz"), "wt")
fx = gzip.open(os.path.join(D, "common_windows", "outputs.jsonl.gz"), "wt")
cz = lambda z: [[float(x.real), float(x.imag)] for x in z]
tot = {}
for N in (4, 6, 8):
    rng = np.random.default_rng(np.random.SeedSequence([ea.SEED2, PHASE, zlib.crc32(SCN.encode()), N, int(SIGMA*1e4), int(PMISS*100)]))
    for si in range(NSYS):
        S = bd.System(SCN, N, rng)
        for tr in range(NTR):
            for t in S.ts:
                k = round(t/DT); zt, _ = S.states[k]; zpt, _ = S.states[k - round(DELTA/DT)]
                lab, tau, pairs = S.label(t)
                if lab == "amb": continue
                kn = np.where(rng.random(len(zt)) >= PMISS)[0]; kp = np.where(rng.random(len(zpt)) >= PMISS)[0]
                zn = zt[kn] + SIGMA*(rng.standard_normal(len(kn)) + 1j*rng.standard_normal(len(kn)))
                zp = zpt[kp] + SIGMA*(rng.standard_normal(len(kp)) + 1j*rng.standard_normal(len(kp)))
                wid = f"B-N{N}-s{si}-r{tr}-t{round(t, 4)}"
                ft.write(json.dumps(dict(window_id=wid, label=lab, tau_next=(None if not np.isfinite(tau) else float(tau)),
                                         true_pairs_obs_index=sorted([[int(a), int(b)] for a, b in pairs]) if lab == "pos" else [],
                                         observed_true_root_index_t=[int(x) for x in kn], observed_true_root_index_tm=[int(x) for x in kp])) + "\n")
                fo.write(json.dumps(dict(window_id=wid, system_id=si, trial_id=tr, N=N, t=float(t), sigma=SIGMA, p_miss=PMISS, alpha=ea.ALPHA, delta=DELTA, Tw=TW,
                                         roots_t=cz(zn), roots_t_minus_delta=cz(zp))) + "\n")
                outs = {}
                if len(zn) < 2:
                    for b in BANDS: outs[f"{b[0]}-{b[1]}"] = {v: dict(out=1, pair=None, tau_est=None, pair_ok=None) for v, _ in VARS}
                else:
                    F = ea.features(zn, zp, SIGMA)
                    for b in BANDS:
                        base = dict(gmin=2, band=b); r = {}
                        for v, e in VARS:
                            out, pr, te, fb = ea.decide(F, base, v, e)
                            pok = None
                            if out == 2:
                                pok = bool(lab == "pos" and (min(kn[pr[0]], kn[pr[1]]), max(kn[pr[0]], kn[pr[1]])) in pairs)
                            r[v] = dict(out=int(out), pair=(None if pr is None else [int(pr[0]), int(pr[1])]), tau_est=(None if not np.isfinite(te) else float(te)), pair_ok=pok, fallback=int(fb))
                            c = tot.setdefault((f"{b[0]}-{b[1]}", v), dict(npos=0, nneg=0, hit=0, wrong=0, fa=0, unc_pos=0))
                            if lab == "pos": c["npos"] += 1; c["hit"] += (out == 2 and pok); c["wrong"] += (out == 2 and not pok); c["unc_pos"] += out == 1
                            else: c["nneg"] += 1; c["fa"] += out == 2
                        outs[f"{b[0]}-{b[1]}"] = r
                fx.write(json.dumps(dict(window_id=wid, label_hidden_from_detector=True, outputs=outs)) + "\n")
for f in (fo, ft, fx): f.close()
json.dump({f"{k[0]}|{k[1]}": v for k, v in tot.items()}, open(os.path.join(D, "common_windows", "check_totals.json"), "w"), indent=1, default=int)
for k, v in sorted(tot.items()):
    if k[1] in ("A", "B"): print(k, v, "hit=%.4f FA=%.4f wrong=%.4f" % (v["hit"]/v["npos"], v["fa"]/v["nneg"], v["wrong"]/v["npos"]))
