"""Export generating definitions (noise-free) of the 36 systems behind common_windows (B, N=4,6,8, 12 systems each).
RNG consumption replicates export_common_windows.py / eta_ablation.run_task; no labels are exported.
Run: python3 -I export_system_spec.py
"""
import gzip, json, os, sys, zlib, importlib.util
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); sys.argv = [sys.argv[0]]
sp = importlib.util.spec_from_file_location("eta_ablation", os.path.join(D, "eta_ablation.py"))
ea = importlib.util.module_from_spec(sp); sys.modules["eta_ablation"] = ea; sp.loader.exec_module(ea)
bd = ea.bd; DT, DELTA = ea.DT, ea.DELTA
SIGMA, PMISS, NSYS, NTR, PHASE, SCN = 0.05, 0.0, 12, 8, 2, "B"
cap = {}; orig = bd.make_system
def wrapped(scn, N, rng):
    r, a = orig(scn, N, rng); cap["r"] = np.array(r, float); cap["a"] = a; return r, a
bd.make_system = wrapped
f = gzip.open(os.path.join(D, "common_windows", "system_spec.jsonl.gz"), "wt")
for N in (4, 6, 8):
    rng = np.random.default_rng(np.random.SeedSequence([ea.SEED2, PHASE, zlib.crc32(SCN.encode()), N, int(SIGMA*1e4), int(PMISS*100)]))
    for si in range(NSYS):
        S = bd.System(SCN, N, rng)
        wt = []
        for tr in range(NTR):
            for t in S.ts:
                lab, tau, pairs = S.label(t)
                if lab == "amb": continue
                rng.random(N); rng.random(N); rng.standard_normal(N); rng.standard_normal(N); rng.standard_normal(N); rng.standard_normal(N)
                wt.append(round(t, 4))
        f.write(json.dumps(dict(system_id=f"B-N{N}-s{si}", N=N, alpha_signed=float(cap["a"]), beta=0.0, initial_real_roots=[float(x) for x in cap["r"]],
                                initial_poly_coeffs_ascending=[float(x) for x in S.c0], dt=DT, delta=DELTA, window_times_per_trial=[round(float(t), 4) for t in S.ts], n_trials=NTR)) + "\n")
f.close()
