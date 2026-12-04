import csv
import json
import os
from pathlib import Path

import numpy as np

from .reference import ALERT, AMB, NEG, POS, PAD, SKIP, UNCERTAIN, cells, tally


root = Path(os.environ.get("SZD_OUTPUT_DIR", Path.cwd())).resolve()
audit = {}
seen = set()
for phase in ['calibration','test']:
    total = {'cells':0,'systems':0,'windows':0,'pos':0,'amb':0,'neg':0}
    for scenario,n,s,p in cells(phase):
        path = root/phase/f'{scenario}_N{n}_s{s:g}_p{p:g}.npz'
        with np.load(path,allow_pickle=False) as f:
            state = f['state']
            ns,nt,nw,nd = state.shape
            assert (ns,nt,nw,nd) == ((5,6,97,72) if phase=='calibration' else (12,8,97,4))
            for initial,a in zip(f['roots_initial'],f['a']):
                identity = (float(a),tuple(initial))
                assert identity not in seen
                seen.add(identity)
            labels = f['label']
            assert not np.isnan(f['tau_next']).any()
            assert np.array_equal(labels, np.where(f['tau_next']<=.06,POS,
                                                  np.where(f['tau_next']<=.12,AMB,NEG)))
            ids = f['observed_id']
            z = f['observed']
            assert np.array_equal(np.isfinite(z),ids!=PAD)
            assert np.all((ids[:, :, :,0]!=PAD).sum(axis=-1)[labels[:,None,:].repeat(nt,axis=1)==AMB]==0)
            short = ((ids[:,:,:,0]!=PAD).sum(axis=-1)<2)&(labels[:,None,:]!=AMB)
            assert np.all(state[short]==UNCERTAIN)
            assert np.isin(state,[SKIP,0,UNCERTAIN,ALERT]).all()
            predicted = f['alert_observed_indices']
            assert np.all(predicted[state!=ALERT]==-1)
            system,trial,window,detector = np.where(state==ALERT)
            chosen = predicted[system,trial,window,detector]
            assert np.all((chosen>=0)&(chosen<n)) and np.all(chosen[:,0]<chosen[:,1])
            chosen_ids = np.sort(ids[system[:,None],trial[:,None],window[:,None],0,chosen],axis=1)
            assert np.all(chosen_ids!=PAD)
            event = f['next_event'][system,window]
            pairs = f['event_pair'][system,np.maximum(event,0)]
            correct = (labels[system,window]==POS)&np.any(np.all(chosen_ids[:,None,:]==pairs,axis=2),axis=1)
            assert not f['correct'][state!=ALERT].any()
            assert np.array_equal(correct,f['correct'][system,trial,window,detector])
            total['cells'] += 1
            total['systems'] += ns
            total['windows'] += ns*nt*nw
            for key,label in [('pos',POS),('neg',NEG),('amb',AMB)]:
                total[key] += int((labels==label).sum())*nt
            assert total['windows']==total['pos']+total['neg']+total['amb']
        tally(path)
    audit[phase] = total

for filename,count in [('test_metrics.csv',26*30),('test_metrics_by_degree.csv',73*30)]:
    with (root/filename).open() as f:
        records = list(csv.DictReader(f))
    assert len(records)==count
    assert len({tuple(row[k] for k in ('scenario','N','sigma','p_miss','detector','metric'))
                for row in records})==count
    for row in records:
        denominator = int(float(row['denominator']))
        assert 0 <= int(float(row['numerator'])) <= denominator
        if denominator:
            assert float(row['estimate']) == int(float(row['numerator']))/denominator
            assert 0 <= float(row['ci95_lo']) <= float(row['ci95_hi']) <= 1
            assert 0 < int(row['valid_bootstrap']) <= 2000
        else:
            assert all(not row[k] for k in ('estimate','ci95_lo','ci95_hi'))
            assert int(row['valid_bootstrap'])==0

(root/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(json.dumps(audit,indent=2))
