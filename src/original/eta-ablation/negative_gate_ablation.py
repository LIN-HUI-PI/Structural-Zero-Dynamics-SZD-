"""Single-variable ablation of the pool condition W > -k*sW (detector A, band [0.1,2.0], gmin 2) on common_windows (0d8d445). k=2 is the original; k=0 excludes negative observed Re d^2 (tau_iso < 0). Run from this directory: python3 negative_gate_ablation.py"""
import gzip, json, sys, os, importlib.util
import numpy as np
D = os.getcwd(); sys.argv=[sys.argv[0]]
sp = importlib.util.spec_from_file_location("eta_ablation", os.path.join(D, "eta_ablation.py")); ea = importlib.util.module_from_spec(sp); sys.modules["eta_ablation"]=ea; sp.loader.exec_module(ea)
TW=ea.TW
obs={}; 
for l in gzip.open("common_windows/observations.jsonl.gz","rt"):
    r=json.loads(l); obs[r["window_id"]]=r
tru={json.loads(l)["window_id"]:json.loads(l) for l in gzip.open("common_windows/truth.jsonl.gz","rt")}
out={json.loads(l)["window_id"]:json.loads(l)["outputs"] for l in gzip.open("common_windows/outputs.jsonl.gz","rt")}
# patch decide with k (W > -k sW)
def decide_k(F, base, k):
    pool=(F["tau_iso"]<2*TW)&(F["W"]>-k*F["sW"])
    if not pool.any(): return 0,None
    lo,hi=base["band"]; rho,sr=F["rho"],F["srho"]
    with np.errstate(invalid="ignore"):
        reject=((rho+2*sr)<lo)|((rho-2*sr)>hi); okc=((rho-2*sr)>=lo)&((rho+2*sr)<=hi)
    okn=F["g"]>=base["gmin"]
    cand=pool&(F["tau_iso"]<TW)&~reject; good=cand&okc&okn
    if good.any():
        kk=int(np.argmin(np.where(good,F["tau_iso"],np.inf))); return 2,(F["iu"][kk],F["ju"][kk])
    return (1,None) if cand.any() else (0,None)
# first: characterize my 569 FAs
band=(0.1,2.0); base=dict(gmin=2,band=band)
feat={}
neg=0;tot=0;fa_ids=[]
for wid,o in out.items():
    if tru[wid]["label"]!="neg": continue
    a=o["0.1-2.0"]["A"]
    if a["out"]==2:
        fa_ids.append(wid)
sel_tau=[]
for wid in fa_ids:
    r=obs[wid]; zn=np.array([complex(*x) for x in r["roots_t"]]); zp=np.array([complex(*x) for x in r["roots_t_minus_delta"]])
    F=ea.features(zn,zp,0.05); i,j=out[wid]["0.1-2.0"]["A"]["pair"]
    k=[m for m in range(len(F["iu"])) if F["iu"][m]==i and F["ju"][m]==j][0]
    sel_tau.append(F["tau_iso"][k])
sel_tau=np.array(sel_tau); print("my FA windows",len(fa_ids),"selected tau_iso<0:",(sel_tau<0).sum(),"range",sel_tau.min(),sel_tau.max())
# ablation over k
for k in (2.0,1.0,0.5,0.0):
    h=w=fa=npos=nneg=up=0
    for wid,r in obs.items():
        zn=np.array([complex(*x) for x in r["roots_t"]]); zp=np.array([complex(*x) for x in r["roots_t_minus_delta"]])
        F=ea.features(zn,zp,0.05); o,pr=decide_k(F,base,k); lab=tru[wid]["label"]
        if lab=="pos":
            npos+=1
            if o==2:
                ok=[list(map(int,[pr[0],pr[1]]))]==[list(p) for p in tru[wid]["true_pairs_obs_index"]] or [int(pr[0]),int(pr[1])] in [list(p) for p in tru[wid]["true_pairs_obs_index"]]
                h+=ok; w+=(not ok)
        else:
            nneg+=1; fa+=(o==2)
    print(f"k={k}: hit {h}/{npos}={h/npos:.4f} wrong {w/npos:.4f} FA {fa}/{nneg}={fa/nneg:.4f}")
