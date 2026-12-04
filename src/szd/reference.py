from pathlib import Path
import argparse
import csv
import hashlib
import itertools
import json
import math
import os

import numpy as np
from scipy.optimize import linear_sum_assignment

# The numerical engine is the frozen v0.1 independent implementation.  The
# public wrapper only redirects generated artifacts away from site-packages.
ROOT = Path(os.environ.get("SZD_OUTPUT_DIR", Path.cwd())).resolve()
DECISIONS = Path(__file__).with_name("decisions.md")
ALPHA, TW, DELTA, REAL_TOL = 0.5, 0.06, 0.04, 1e-6
TIMES = np.arange(4, 101) / 100
SCAN = np.arange(561) / 500
DEGREES = dict(A=(2,), B=(4,6,8), C=(4,6,8), D=(2,4,6,8),
               E1=(2,4,6,8), E2=(2,4,6,8), AF=(2,), BF=(4,6,8))
SEEDS = dict(calibration=721049, test=3862407, bootstrap=930851)
BASE = list(itertools.product((2,3,5,8), ((.5,1.5),(.3,2.),(.7,1.3))))
ETA = (.05,.1,.2,.5,1.)
SKIP, NONE, UNCERTAIN, ALERT = -1, 0, 1, 2
AMB, NEG, POS = -1, 0, 1
PAD = -99


def cells(phase):
    for scenario, degrees in DEGREES.items():
        if scenario in ('AF', 'BF'):
            noise = ([(.01,.2),(.03,.2)] if phase == 'calibration' else
                     list(itertools.product((.05,.1),(.2,.4))))
        else:
            noise = [(s,0.) for s in (.001,.01,.03 if phase == 'calibration' else .05)]
        yield from ((scenario,n,s,p) for n in degrees for s,p in noise)


def generate(scenario, n, rng):
    if scenario in ('A','AF'):
        roots = np.array([-1.,1.]) * rng.uniform(.6,1.6)/2
    elif scenario == 'C':
        s = rng.uniform(.25,.4)
        left_count = (n-3)//2
        right_count = n-3-left_count
        left = -s-rng.uniform(1.2,1.6)-np.r_[0.,np.cumsum(rng.uniform(.5,1.,max(0,left_count-1)))] if left_count else []
        right = s+rng.uniform(1.2,1.6)+np.r_[0.,np.cumsum(rng.uniform(.5,1.,right_count-1))]
        roots = np.sort(np.r_[left,-s,0.,s,right])
    else:
        gaps = rng.uniform(.4,1.2,n-1) if n > 2 or scenario not in ('E1','E2') else np.empty(1)
        if scenario in ('E1','E2'):
            index = rng.integers(n-1) if n > 2 else 0
            gaps[index] = rng.uniform(.2,.35)
        roots = np.r_[0.,np.cumsum(gaps)]
        if n > 2 or scenario == 'D':
            roots -= roots.mean()
    return roots, {'D':-ALPHA,'E2':-ALPHA,'E1':ALPHA/200}.get(scenario, ALPHA)


class Flow:
    def __init__(self, initial, a):
        coefficients = np.poly(initial)
        self.n = len(initial)
        self.terms = np.zeros((self.n//2+1,self.n+1))
        self.terms[0] = coefficients
        for m in range(1,len(self.terms)):
            derivative = np.polyder(coefficients,2*m)
            self.terms[m,2*m:] = derivative * a**m / math.factorial(m)

    def roots(self, times):
        times = np.asarray(times)
        coefficients = times[...,None] ** np.arange(len(self.terms)) @ self.terms
        shape = times.shape+(self.n,self.n)
        companion = np.zeros(shape)
        companion[...,0,:] = -coefficients[...,1:]
        rows = np.arange(1,self.n)
        companion[...,rows,rows-1] = 1
        return np.linalg.eigvals(companion).astype(complex)

    def real_count(self, t):
        return int((abs(self.roots(t).imag)<REAL_TOL).sum())


def truth(flow, a):
    counts = (abs(flow.roots(SCAN).imag)<REAL_TOL).sum(axis=-1)
    if a < 0:
        assert np.all(counts == flow.n)
        return []
    assert np.all(np.diff(counts) <= 0) and counts[0] == flow.n

    def locate(left,right,before,after):
        if before == after:
            return []
        if right-left <= 1e-12:
            return [(0.5*(left+right), (before-after)//2)]
        middle = 0.5*(left+right)
        count = flow.real_count(middle)
        assert after <= count <= before and (count-after)%2 == 0
        return locate(left,middle,before,count)+locate(middle,right,count,after)

    active = list(range(flow.n))
    events = []
    for k in np.flatnonzero(np.diff(counts)<0):
        for time, losses in locate(SCAN[k],SCAN[k+1],counts[k],counts[k+1]):
            roots = flow.roots(time-1e-5)
            real = np.sort(roots.real[abs(roots.imag)<REAL_TOL])
            assert len(real) == len(active), ('event pair localization', time, len(real), active)
            taken, pairs = set(), []
            for i in np.argsort(np.diff(real),kind='stable'):
                if not taken.intersection((i,i+1)):
                    pairs.append((active[i],active[i+1]))
                    taken.update((i,i+1))
                    if len(pairs) == losses:
                        break
            assert len(pairs) == losses
            active = [identity for i,identity in enumerate(active) if i not in taken]
            events.append((time,pairs))
    return events


def snapshots(flow, events):
    times = np.arange(101)/100
    roots = flow.roots(times)
    ids = np.empty(roots.shape, dtype=np.int8)
    for k,(t,z) in enumerate(zip(times,roots)):
        order = np.lexsort((z.imag,z.real))
        roots[k] = z[order]
        real = abs(roots[k].imag)<REAL_TOL
        removed = {i for time,pairs in events if time <= t for pair in pairs for i in pair}
        active = [i for i in range(flow.n) if i not in removed]
        assert len(active) == real.sum(), ('sample real count', t, events)
        ids[k,real] = active
        ids[k,~real] = -1-np.arange((~real).sum())
    return roots,ids


def observe(z, ids, sigma, missing, rng):
    order = rng.permutation(len(z))
    order = order[rng.random(len(z)) >= missing]
    noise = sigma*(rng.normal(size=len(order))+1j*rng.normal(size=len(order)))
    return z[order]+noise, ids[order]


def features(z, previous, sigma):
    pairs = np.array(list(itertools.combinations(range(len(z)),2)),dtype=int).reshape(-1,2)
    i,j = pairs.T
    d = z[i]-z[j]
    w = d*d
    W = w.real
    variance = 8*abs(d)**2*sigma**2+16*sigma**4
    G = abs(d)/sigma
    environment = np.zeros(len(i),complex)
    for k,root in enumerate(z):
        other = (i != k)&(j != k)
        environment[other] += 1/((z[i[other]]-root)*(z[j[other]]-root))
    q = w*environment/2
    eta = abs(q)
    iso = W/(8*ALPHA)
    corrected = iso.copy()
    valid = (eta>1e-12)&(eta<.9)
    corrected[valid] *= (-np.log1p(-q[valid])/q[valid]).real
    rho = np.full(len(i),np.nan)
    srho = rho.copy()
    if len(z)>=2 and len(previous)>=2:
        mapping = np.full(len(z),-1)
        row,col = linear_sum_assignment(abs(z[:,None]-previous))
        mapping[row] = col
        matched = (mapping[i]>=0)&(mapping[j]>=0)
        past = previous[mapping[i[matched]]]-previous[mapping[j[matched]]]
        past_variance = 8*abs(past)**2*sigma**2+16*sigma**4
        rho[matched] = (W[matched]-(past*past).real)/(-8*ALPHA*DELTA)
        srho[matched] = np.sqrt(variance[matched]+past_variance)/(8*ALPHA*DELTA)
    pool = (iso<2*TW)&(W>-2*np.sqrt(variance))
    return pairs, pool, iso, corrected, rho-2*srho, rho+2*srho, G, eta, ~valid


def classify(f, settings, current_count):
    pairs,pool,iso,corrected,lower,upper,G,eta,_ = f
    if current_count < 2:
        return [(UNCERTAIN,-1)]*len(settings)
    result = []
    for g,band,gate,use_correction in settings:
        lo,hi = band
        estimate = corrected if use_correction else iso
        candidate = pool&(estimate<TW)&~((upper<lo)|(lower>hi))
        good = np.flatnonzero(candidate&(lower>=lo)&(upper<=hi)&(G>=g)&(eta<=gate))
        if len(good):
            result.append((ALERT,good[np.argmin(estimate[good])]))
        else:
            result.append((UNCERTAIN if candidate.any() else NONE,-1))
    return result


def canonical(g,band,eta):
    return [(g,band,gate,correct) for correct in (False,True) for gate in (np.inf,eta)]


def run_cell(cell, phase, frozen=None):
    scenario,n,sigma,missing = cell
    cell_index = list(cells(phase)).index(cell)
    rng = np.random.default_rng(np.random.SeedSequence([SEEDS[phase],cell_index]))
    ns,nt = (5,6) if phase == 'calibration' else (12,8)
    phase_path = ROOT/phase
    phase_path.mkdir(exist_ok=True)
    dest = phase_path/f'{scenario}_N{n}_s{sigma:g}_p{missing:g}.npz'
    dimensions = (ns,nt,len(TIMES))
    # Calibration keeps every evaluated A and B configuration so the freeze
    # can be audited without regenerating observations.
    settings = ([(g,band,gate,False) for g,band in BASE for gate in (np.inf,*ETA)]
                if frozen is None else canonical(frozen['g_min'],frozen['band'],frozen['eta_max']))
    if dest.exists():
        return dest
    shape = dimensions+(len(settings),)
    output = np.full(shape,SKIP,np.int8)
    selected = np.full(shape+(2,),-1,np.int8)
    scores = np.zeros(shape,bool)
    z_observed = np.full(dimensions+(2,n),np.nan+1j*np.nan)
    ids_observed = np.full(z_observed.shape,PAD,np.int8)
    fallback = np.zeros(dimensions+(2,),np.uint8)
    labels = np.full((ns,len(TIMES)),NEG,np.int8)
    tau = np.full(labels.shape,np.inf)
    next_event = np.full(labels.shape,-1,np.int8)
    initials = np.empty((ns,n))
    signed_alpha = np.empty(ns)
    event_times = np.full((ns,n//2),np.nan)
    event_pairs = np.full((ns,n//2,n//2,2),-1,np.int8)
    for system in range(ns):
        initials[system],a = generate(scenario,n,rng)
        signed_alpha[system] = a
        flow = Flow(initials[system],a)
        events = truth(flow,a)
        roots,ids = snapshots(flow,events)
        for e,(time,event_pair) in enumerate(events):
            event_times[system,e] = time
            event_pairs[system,e,:len(event_pair)] = event_pair
        for w,t in enumerate(TIMES):
            later = next((e for e,(time,_) in enumerate(events) if time>t),-1)
            next_event[system,w] = later
            true_pairs = set()
            if later >= 0:
                time,pair_set = events[later]
                tau[system,w] = time-t
                if time-t <= TW:
                    labels[system,w] = POS
                    true_pairs = set(pair_set)
                elif time-t <= 2*TW:
                    labels[system,w] = AMB
                    continue
            for trial in range(nt):
                k = (system,trial,w)
                z,zi = observe(roots[w+4],ids[w+4],sigma,missing,rng)
                previous,pi = observe(roots[w],ids[w],sigma,missing,rng)
                for snap,(values,identities) in enumerate(((z,zi),(previous,pi))):
                    z_observed[k+(snap,slice(len(values)))] = values
                    ids_observed[k+(snap,slice(len(values)))] = identities
                f = features(z,previous,sigma)
                fallback[k] = (f[-1].sum(),len(f[-1]))
                for d,(state,pair_idx) in enumerate(classify(f,settings,len(z))):
                    index = k+(d,)
                    output[index] = state
                    if state == ALERT:
                        pair = f[0][pair_idx]
                        selected[index] = pair
                        scores[index] = tuple(sorted(zi[pair])) in true_pairs
    temp = dest.with_suffix('.partial.npz')
    np.savez_compressed(temp, time=TIMES, roots_initial=initials, a=signed_alpha, label=labels,
                        tau_next=tau,next_event=next_event,event_time=event_times,event_pair=event_pairs,
                        observed=z_observed, observed_id=ids_observed,state=output,
                        alert_observed_indices=selected, correct=scores, fallback_counts=fallback)
    temp.replace(dest)
    return dest


def tally(path):
    with np.load(path) as f:
        labels = f['label'][:,None,:,None]
        state = f['state']
        correct = f['correct']
        fall = f['fallback_counts'].sum(axis=(1,2))
        pos,neg = labels==POS,labels==NEG
        alert,unc,none = state==ALERT,state==UNCERTAIN,state==NONE
        assert np.array_equal(state==SKIP,np.broadcast_to(labels==AMB,state.shape))
        pos_count = np.broadcast_to(pos,state.shape).sum(axis=(1,2))
        neg_count = np.broadcast_to(neg,state.shape).sum(axis=(1,2))
        hit,wrong,unc_pos,miss,fa,unc_neg = (
            x.sum(axis=(1,2)) for x in (pos&alert&correct,pos&alert&~correct,pos&unc,
                                        pos&none,neg&alert,neg&unc))
        assert np.array_equal(pos_count,hit+wrong+unc_pos+miss)
        assert (fa+unc_neg<=neg_count).all()
        fnum,fden = (np.broadcast_to(fall[:,k,None],hit.shape) for k in (0,1))
        numerators = np.stack((hit,fa,wrong,unc_pos,unc_neg,miss,unc_pos+unc_neg,fnum),axis=-1)
        denominators = np.stack((pos_count,neg_count,pos_count,pos_count,neg_count,
                                 pos_count,pos_count+neg_count,fden),axis=-1)
        return np.stack((numerators,denominators),axis=-1)


def freeze(paths):
    totals = sum(tally(path).sum(axis=0) for path in paths)
    estimates = totals[:,:,0]/totals[:,:,1]
    objectives = estimates[:,0]-10*estimates[:,1]
    base_order = list(range(0,len(objectives),1+len(ETA)))

    def best(order):
        winner = order[0]
        for i in order[1:]:
            if objectives[i] > objectives[winner]+1e-12:
                winner = i
        return winner

    base = best(base_order)
    chosen = best(list(range(base+1,base+1+len(ETA))))
    g,band = BASE[base//(1+len(ETA))]
    eta = ETA[chosen-base-1]
    grid = []
    for i in range(len(objectives)):
        grid_g,grid_band = BASE[i//(1+len(ETA))]
        gate = (i%(1+len(ETA)))-1
        grid.append(dict(g_min=grid_g,band=grid_band,eta_max=None if gate<0 else ETA[gate],
                         selection_stage=('base' if gate<0 else 'eta' if i//6==base//6 else None),
                         hit=estimates[i,0],false_alarm=estimates[i,1],J=objectives[i],
                         hit_count=int(totals[i,0,0]),pos_count=int(totals[i,0,1]),
                         false_alarm_count=int(totals[i,1,0]),neg_count=int(totals[i,1,1])))
    return dict(g_min=g,band=band,eta_max=eta,seeds=SEEDS,
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                decisions_sha256=hashlib.sha256(DECISIONS.read_bytes()).hexdigest(),
                grid=grid)


METRICS = ('hit','false_alarm','wrong_pair','unc_pos','unc_neg','miss','unc_all','tau_cor_fallback')


def report(path, records, phase, frozen, by_degree):
    rng = np.random.default_rng(np.random.SeedSequence([SEEDS['bootstrap'],phase=='test',by_degree]))
    grouped = {}
    for cell,raw in records.items():
        scenario,n,sigma,missing = cell
        key = (scenario,n if by_degree else 'pooled',sigma,missing)
        grouped.setdefault(key,[]).append(raw)
    with path.open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['phase','scenario','N','sigma','p_miss','detector','systems','metric',
                         'numerator','denominator','estimate','ci95_lo','ci95_hi','valid_bootstrap'])
        for key,strata in grouped.items():
            total = sum(s.sum(axis=0) for s in strata)
            bootstrap = sum(s[rng.integers(len(s),size=(2000,len(s)))].sum(axis=1) for s in strata)
            for d,detector in enumerate('ABCD'):
                for m,metric in enumerate(METRICS):
                    if metric=='tau_cor_fallback' and detector in 'AB':
                        continue
                    num,den = total[d,m]
                    bnum,bden = bootstrap[:,d,m].T
                    if (bden>0).any():
                        lower,upper = np.quantile(bnum[bden>0]/bden[bden>0],[.025,.975])
                    else:
                        lower,upper = None,None
                    writer.writerow([phase,*key,detector,sum(map(len,strata)),metric,num,den,
                                     num/den if den else None,lower,upper,int((bden>0).sum())])


def run(phase):
    from concurrent.futures import ProcessPoolExecutor
    frozen_path = ROOT/'frozen.json'
    frozen = json.loads(frozen_path.read_text()) if phase == 'test' else None
    if phase == 'test':
        assert frozen['source_sha256'] == hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        assert frozen['decisions_sha256'] == hashlib.sha256(DECISIONS.read_bytes()).hexdigest()
    phase_cells = list(cells(phase))
    workers = max(1, int(os.environ.get("SZD_WORKERS", "6")))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        paths = []
        for cell,path in zip(phase_cells,pool.map(run_cell,phase_cells,itertools.repeat(phase),itertools.repeat(frozen))):
            paths.append(path)
            print(phase,len(paths),len(phase_cells),cell,flush=True)
    if phase == 'calibration':
        frozen = freeze(paths)
        with frozen_path.open('x') as stream:
            json.dump(frozen,stream,indent=2,allow_nan=False)
        print({k:frozen[k] for k in ('g_min','band','eta_max')},flush=True)
    else:
        records = {cell:tally(path) for cell,path in zip(phase_cells,paths)}
        report(ROOT/'test_metrics.csv',records,phase,frozen,False)
        report(ROOT/'test_metrics_by_degree.csv',records,phase,frozen,True)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase',choices=('calibration','test'))
    run(parser.parse_args().phase)
