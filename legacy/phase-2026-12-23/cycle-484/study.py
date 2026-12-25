"""Train, compile and stress test scientific updates on archived physical spectra."""
from pathlib import Path
from itertools import combinations
import json
import sys

import numpy as np
from scipy.optimize import linprog

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'cycle-479'))
from merge import load

_, data = load()
y = data / 1000
ids = np.random.default_rng(479).permutation(len(y))
train, test = y[ids[:37]], y[ids[37:]]
mean = train.mean(axis=0)
n = len(mean)
eye = np.eye(n)
prefix = np.cumsum(eye,axis=0) / np.arange(1,n+1)[:,None]

def fit(method, pool, target):
    best = None
    for i,j in pool:
        d = eye[j] - eye[i]
        dif = (train - mean) @ d
        gain = d / 2 if method=='local' else (train-mean).T @ dif / (dif @ dif)
        post = mean + dif[:,None]*gain
        loss = np.mean((post[:,target]-train[:,target])**2)
        if best is None or loss < best[0]:
            best = (loss, i, j, gain)
    _,i,j,gain = best
    return dict(i=i,j=j,gain=gain.tolist(),method=method)

def evaluate(child):
    i,j = child['i'],child['j']
    d = eye[j]-eye[i]
    gain = np.array(child['gain'])
    projection = eye - np.outer(gain,d)
    # Support function of inherited uncertainty set, for the chosen update only.
    direction = projection[0]
    opt = linprog(direction,A_ub=np.vstack([prefix,-prefix]),b_ub=np.ones(2*n),
                  bounds=[(-4,4)]*n,method='highs')
    assert opt.success
    drift = opt.x
    def update(old,reading):
        return old + np.outer(reading-old@d,gain)
    reading=test@d
    ref=update(mean,reading)
    changed=update(mean+drift,reading)
    # Functional coordinate migration: z=S x; covector transforms contragrediently.
    S=np.diag(np.arange(1,n+1.))[:,::-1]
    inv=np.linalg.inv(S)
    z=S@(mean+drift)
    converted=(z+(reading-z@(d@inv))[:,None]*(S@gain))@inv.T
    assert np.allclose(converted,changed)
    assert np.allclose(changed-ref,projection@drift)
    old=ref[:,0]<=125
    new=changed[:,0]<=125
    truth=test[:,0]<=125
    def score(action):
        useful=int(sum(action&truth))
        damage=int(sum(action&~truth))
        return dict(approvals=int(sum(action)),useful=useful,physical_exceedances=damage)
    return dict(child=child, rmse0=float(np.mean((ref[:,0]-test[:,0])**2)**.5),
                rmse_all=float(np.mean((ref-test)**2)**.5), error_after=float(opt.fun),
                drift=drift.tolist(),old_bound=float(abs(prefix@drift).max()),
                credible=score(old),redirected=score(new),flips=int(sum(old!=new)),
                additional_exceedances=int(sum(new&~old&~truth)),
                extra_useful=int(sum(new&~old&truth)),verified_coordinate_change=True)

pairs=list(combinations(range(n),2))
path=[(i,i+1) for i in range(n-1)]
children={name:fit(method,pool,0) for name,method,pool in [
    ('parent','local',path),('long_pair','local',pairs),
    ('learned_update','regression',path),('redesigned','regression',pairs)]}
(HERE/'children.json').write_text(json.dumps(children,indent=2))
result={k:evaluate(v) for k,v in json.loads((HERE/'children.json').read_text()).items()}
# Distinct investigation after method handoff: target the opposite endpoint.
# Compare reuse of the old pair to re-solving its experimental design.
for name,target in [('fixed',children['redesigned']),('retargeted',fit('regression',pairs,9))]:
    d=eye[target['j']]-eye[target['i']]
    pred=mean+np.outer((test-mean)@d,target['gain'])
    result[name+'_new_task']=dict(pair=[target['i'],target['j']],
                                   rmse=float(np.mean((pred[:,9]-test[:,9])**2)**.5))
result['no_read']=float(np.mean((mean[0]-test[:,0])**2)**.5)
(HERE/'results.json').write_text(json.dumps(result,indent=2))
for k,r in result.items():
    if isinstance(r,dict) and 'child' in r: print(k,r['child']['i'],r['child']['j'],r['rmse0'],r['old_bound'],r['error_after'],r['credible'],r['redirected'])
    else: print(k,r)
