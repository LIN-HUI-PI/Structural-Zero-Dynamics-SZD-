import argparse
import csv
import hashlib
import json
from itertools import product
from math import factorial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

DEGREES = {"A": (2,), "B": (4, 6, 8), "C": (4, 6, 8), "D": (2, 4, 6, 8),
           "E1": (2, 4, 6, 8), "E2": (2, 4, 6, 8)}
BASE = list(product((2, 3, 5, 8), ((.5, 1.5), (.3, 2.), (.7, 1.3))))
ETA = (.05, .1, .2, .5, 1.)
SEEDS = {1: 4031201, 2: 4031202}
TIMES = np.arange(4, 101) / 100
SCAN = np.arange(561) / 500
METRICS = ["hit", "wrong_pair", "unc_pos", "miss", "false_alarm", "unc_neg"]
HEADER = ["scenario", "N", "sigma", "p_miss", "system", "detector", "n_pos", "n_neg",
          *METRICS, "alerts", "small_q_alerts", "invalid_q_alerts"]

def initial(scenario, degree, rng):
    name = scenario.rstrip("F")
    if name == "A":
        half = rng.uniform(.6, 1.6) / 2
        return np.array([-half, half]), .5
    if name == "C":
        s = rng.uniform(.25, .4)
        extras = []
        left = (degree-3)//2
        for sign, size in ((1, degree-3-left), (-1, left)):
            if size:
                distance = s + rng.uniform(1.2, 1.6)
                extras.extend(sign * (distance + np.r_[0, rng.uniform(.5, 1., size-1).cumsum()]))
        return np.sort([-s, 0, s, *extras]), .5
    a = {"B": .5, "D": -.5, "E1": .0025, "E2": -.5}[name]
    if name in ("E1", "E2") and degree == 2:
        return np.array([0., rng.uniform(.2, .35)]), a
    gaps = rng.uniform(.4, 1.2, degree-1)
    if name in ("E1", "E2"):
        gaps[rng.integers(degree-1)] = rng.uniform(.2, .35)
    roots = np.r_[0, gaps.cumsum()]
    return roots - roots.mean(), a

def polynomial_flow(r0, a):
    degree = len(r0)
    coeff = np.polynomial.polynomial.polyfromroots(r0)
    derivatives = np.zeros((degree//2+1, degree+1))
    for j in range(len(derivatives)):
        d = np.polynomial.polynomial.polyder(coeff, 2*j)
        derivatives[j, :len(d)] = d * a**j / factorial(j)
    def roots(time):
        t = np.asarray(time)
        coeffs = (t[..., None] ** np.arange(len(derivatives))) @ derivatives
        matrix = np.broadcast_to(np.eye(degree, k=-1, dtype=complex), t.shape+(degree,degree)).copy()
        matrix[..., 0, :] = -coeffs[..., -2::-1]
        return np.linalg.eigvals(matrix)
    return roots

def ground_truth(solve, a, degree):
    root_scan = solve(SCAN)
    counts = (abs(root_scan.imag) < 1e-6).sum(axis=1)
    if a < 0:
        if np.any(counts != degree):
            raise ValueError("Backward root count")
        return []
    if np.any(np.diff(counts) > 0):
        raise ValueError("Nonmonotone scan")
    live = list(range(degree))
    events = []
    for i in np.flatnonzero(np.diff(counts) < 0):
        breaks = []
        for target in range(counts[i], counts[i+1], -2):
            lo, hi = SCAN[i:i+2]
            while hi-lo > 1e-12:
                mid = (lo + hi) / 2
                if (abs(solve(mid).imag) < 1e-6).sum() >= target:
                    lo = mid
                else:
                    hi = mid
            breaks.append((lo+hi)/2)
        clusters = []
        for time in breaks:
            if clusters and time - clusters[-1][0] <= 1e-12:
                clusters[-1][1] += 1
            else:
                clusters.append([time, 1])
        for time, losses in clusters:
            before = solve(time-1e-5)
            sorted_real = np.sort(before.real[abs(before.imag) < 1e-6])
            occupied, pairs = set(), []
            if len(sorted_real) != len(live):
                raise ValueError("Could not identify pre-event real roots")
            for k in np.argsort(np.diff(sorted_real), kind="stable"):
                if k not in occupied and k+1 not in occupied:
                    pairs.append((live[k], live[k+1]))
                    occupied.update((k, k+1))
                    if len(pairs) == losses:
                        break
            if len(pairs) != losses:
                raise ValueError("Incomplete collision pairs")
            live = [j for k, j in enumerate(live) if k not in occupied]
            events.append((time, pairs))
    return events

def snapshots(solve, events, degree):
    times = np.arange(101) / 100
    stored = []
    for t, roots in zip(times, solve(times), strict=True):
        is_real = abs(roots.imag) < 1e-6
        real = np.sort(roots.real[is_real]).astype(complex)
        other = np.sort_complex(roots[~is_real])
        removed = {j for time,pairs in events if time <= t for pair in pairs for j in pair}
        live = [j for j in range(degree) if j not in removed]
        if len(live) != len(real):
            raise ValueError("Event-time and snapshot real counts disagree")
        ids = np.r_[live, -1-np.arange(len(other))].astype(int)
        stored.append((np.r_[real, other], ids))
    return stored

def observe(snapshot, sigma, drop, rng):
    roots, ids = snapshot
    observed = rng.permutation(np.flatnonzero(rng.random(len(roots)) >= drop))
    noise = rng.normal(size=(2, len(observed)))
    return roots[observed] + sigma*(noise[0]+1j*noise[1]), ids[observed]

def features(now, old, sigma):
    i, j = np.triu_indices(len(now), 1)
    d = now[i]-now[j]
    w = d*d
    var = 8*abs(d)**2*sigma**2+16*sigma**4
    x = now[:,None]-now
    inv = np.zeros_like(x)
    np.divide(1, x, out=inv, where=~np.eye(len(now), dtype=bool))
    q = w*np.sum(inv[i]*inv[j], axis=1)/2
    eta = abs(q)
    isolated = w.real/4
    corrected = isolated.copy()
    interior = (eta > 1e-12) & (eta < .9)
    corrected[interior] *= (-np.log(1-q[interior])/q[interior]).real
    rate = np.full(len(i), np.nan)
    sd = rate.copy()
    if len(old) >= 2:
        row, col = linear_sum_assignment(abs(now[:,None]-old))
        mapping = np.full(len(now), -1)
        mapping[row] = col
        match = (mapping[i]>=0)&(mapping[j]>=0)
        previous = old[mapping[i[match]]] - old[mapping[j[match]]]
        old_var = 8*abs(previous)**2*sigma**2+16*sigma**4
        rate[match] = ((previous*previous).real-w.real[match])/.16
        sd[match] = np.sqrt(var[match]+old_var)/.16
    return i, j, np.array([w.real, np.sqrt(var), abs(d)/sigma, eta, isolated, corrected, rate-2*sd, rate+2*sd]).T

def classifications(x, parameters):
    variant, g, (lo,hi), eta_max = parameters
    w, sw, ratio, eta, isolated, corrected, lower, upper = x.transpose(2,0,1)
    tau = corrected if variant in "CD" else isolated
    maybe = (isolated<.12)&(w>-2*sw)&(tau<.06)&~((upper<lo)|(lower>hi))
    good = maybe & (lower>=lo)&(upper<=hi)&(ratio>=g)
    if eta_max is not None:
        good &= eta <= eta_max
    pick = np.argmin(np.where(good, tau, np.inf), axis=1)
    out = np.where(good.any(axis=1), 2, maybe.any(axis=1))
    return out, pick, eta[np.arange(len(x)),pick]

def cells(phase):
    sigmas = (.001,.01,.03 if phase == 1 else .05)
    for name, sizes in DEGREES.items():
        yield from ((name,n,s,0.) for n,s in product(sizes,sigmas))
    conditions = ((.01,.2),(.03,.2)) if phase == 1 else tuple(product((.05,.1),(.2,.4)))
    for name, sizes in (("AF",(2,)),("BF",(4,6,8))):
        yield from ((name,n,s,p) for n,(s,p) in product(sizes,conditions))

def cell_work(task):
    phase, index, cell, settings = task
    name, degree, sigma, drop = cell
    ns, nt = (5,6) if phase==1 else (12,8)
    streams = np.random.SeedSequence([SEEDS[phase],index]).spawn(2*ns)
    result = []
    for sid in range(ns):
        r0,a = initial(name, degree, np.random.default_rng(streams[2*sid]))
        noise = np.random.default_rng(streams[2*sid+1])
        solve = polynomial_flow(r0,a)
        events = ground_truth(solve,a,degree)
        stored = snapshots(solve,events,degree)
        groups = [[] for _ in range(degree+1)]
        positives = ambiguous = 0
        for trial in range(nt):
            for tick,t in enumerate(TIMES,4):
                next_event = next(((e-t,pairs) for e,pairs in events if e>t), (np.inf,[]))
                tau, pairs = next_event
                if .06 < tau <= .12:
                    ambiguous += 1
                    continue
                positive = tau <= .06
                positives += positive
                now, ids = observe(stored[tick],sigma,drop,noise)
                old, _ = observe(stored[tick-4],sigma,drop,noise)
                if len(now)>=2:
                    i,j,x = features(now,old,sigma)
                    correct = np.array([tuple(sorted(pair)) in pairs for pair in zip(ids[i],ids[j])])
                else:
                    x, correct = None, None
                groups[len(now)].append((positive,x,correct))
        count = nt*len(TIMES)-ambiguous
        tallies = np.zeros((len(settings),9),int)
        for k,group in enumerate(groups):
            if not group:
                continue
            pos = np.array([row[0] for row in group])
            if k < 2:
                tallies[:,2] += pos.sum()
                tallies[:,5] += (~pos).sum()
                continue
            x = np.stack([row[1] for row in group])
            valid = np.stack([row[2] for row in group])
            for t, setting in enumerate(settings):
                out,pick,q = classifications(x,setting)
                alert = out==2
                correct = valid[np.arange(len(x)),pick]
                uses_correction = setting[0] in "CD"
                tallies[t] += [(alert&pos&correct).sum(), (alert&pos&~correct).sum(),
                               ((out==1)&pos).sum(), ((out==0)&pos).sum(),
                               (alert&~pos).sum(), ((out==1)&~pos).sum(), alert.sum(),
                               (alert&(q<=1e-12)).sum() if uses_correction else 0,
                               (alert&~(q<.9)).sum() if uses_correction else 0]
        assert np.all(tallies[:,:4].sum(axis=1)==positives)
        result.append((sid, positives, count-positives, tallies))
    return cell,result

def csv_write(path,header,rows):
    with path.open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True)
    grid_rows = []
    with Pool(args.workers) as pool:
        def run(phase,settings):
            tasks = [(phase,i,cell,settings) for i,cell in enumerate(cells(phase))]
            return pool.map(cell_work,tasks)

        def calibrate(settings):
            results = run(1,settings)
            all_systems = [s for _, batch in results for s in batch]
            p = sum(s[1] for s in all_systems)
            n = sum(s[2] for s in all_systems)
            aggregate = sum(s[3] for s in all_systems)
            hit, fa = aggregate[:,0]/p, aggregate[:,4]/n
            merit = hit-10*fa
            choice = 0
            for i,(variant,g,band,eta) in enumerate(settings):
                grid_rows.append((variant,g,*band,eta,p,n,hit[i],fa[i],merit[i]))
                if merit[i] > merit[choice]+1e-12:
                    choice = i
            print(f"phase 1: {p+n} windows; selected {settings[choice]}",flush=True)
            return settings[choice]

        _,g,band,_ = calibrate([("A",g,band,None) for g,band in BASE])
        _,_,_,eta = calibrate([("B",g,band,e) for e in ETA])
        settings = [(v,g,band,eta if v in "BD" else None) for v in "ABCD"]
        csv_write(args.output/"calibration_grid.csv",
                  ["detector","gmin","band_lo","band_hi","eta_max","n_pos","n_neg","hit","false_alarm","J"],grid_rows)
        calibration = dict(gmin=g,band=band,eta_max=eta,seeds=SEEDS)
        calfile = args.output/"calibration.json"
        calfile.write_text(json.dumps(calibration,indent=2)+"\n")
        print("frozen before phase 2:",hashlib.sha256(calfile.read_bytes()).hexdigest(),flush=True)
        results = run(2,settings)

    rows = [(*cell,sid,setting[0],p,n,*counts)
            for cell,batch in results for sid,p,n,tallies in batch
            for setting,counts in zip(settings,tallies,strict=True)]
    csv_write(args.output/"per_system_independent.csv",HEADER,rows)
    print("phase 2:",sum(row[6]+row[7] for row in rows if row[5]=="A"),"windows",flush=True)

if __name__ == "__main__":
    main()
