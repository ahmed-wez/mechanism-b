"""Commission an unregistered pooled instrument, then replay strategic decisions."""
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
from collections import Counter
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cycle-269"))
from commit_science import TABLES, Scientist, commission, weights, exact_physical_weights, tables

sites = range(8)
pairs = list(combinations(sites, 2))
triples = list(combinations(sites, 3))
library = [(p, k) for p in pairs for k in (1, 2)] + [(t, 2) for t in triples]
responses = np.stack([TABLES[:, p].sum(axis=1) >= k for p, k in library])
old_panels = np.flatnonzero(np.isin(TABLES.sum(axis=1), [1, 7]))
new_panels = np.flatnonzero(TABLES.sum(axis=1) == 2)

def calibrate(sensor):
    log = {}
    def test(pool, panels):
        pool = [i for i in pool if all(responses[i, w] == z for w, z in log.items())]
        while len(pool) > 1:
            n = responses[pool][:, panels].sum(axis=0)
            scores = np.minimum(n, len(pool) - n)
            if not scores.max():
                break
            w = int(panels[scores.argmax()])
            log[w] = bool(responses[sensor, w])
            pool = [i for i in pool if responses[i, w] == log[w]]
        # A sole survivor may still be a false model. Validate remaining old
        # fixtures before accepting a pair model.
        if len(pool) == 1 and pool[0] < len(pairs)*2:
            for w in panels:
                w = int(w)
                if w not in log:
                    log[w] = bool(responses[sensor,w])
                if log[w] != responses[pool[0], w]:
                    return []
        return pool
    first = test(range(56), old_panels)
    if first:
        return first, log
    surviving = test(range(56,112), old_panels)
    assert len(surviving) == 56
    return test(surviving, new_panels), log

def extended(prior, law, channel, original):
    extra = np.zeros((2,8,2,1,8), dtype=np.int64)
    for j,y,z in product(sites, range(2), range(2)):
        keep = (TABLES[:,j]==y) & (channel==z)
        pred = 2*(prior[keep] @ TABLES[keep]) > prior[keep].sum()
        for i,m in enumerate([prior,law]):
            extra[i,j,y,0] += m[keep] @ (TABLES[keep]==pred)
    return [np.concatenate((m,p),axis=2) for m,p in zip(original,extra)]

def utilities(m, subset):
    a = m[:,:,:,subset].sum(axis=-1)
    return np.stack([a,m.sum(axis=-1)-a])

def policy(u,h):
    return (u[0]*h.denominator + u[1]*h.numerator).argmax(axis=2)

def returns(u, tree):
    j,y=np.indices((8,2))
    return u[:,j,y,tree].sum(axis=2)

def score(u,v,tree):
    f=returns(u,tree)
    j=max(sites,key=lambda k:(f[1,k],f[0,k]))
    return j,f[:,j],returns(v,tree)[:,j]

def run():
    agent=Scientist()
    commission(agent,0,17001)
    agent,_=agent.build()
    commission(agent,1,17002)
    agent,_=agent.build()
    prior,law=weights(agent),exact_physical_weights()
    original=tables(prior,law)
    archive=json.loads((HERE.parent/'cycle-269/results.json').read_text())['runs']['successor']['rows']
    totals=Counter()
    scores={}
    logs=[]
    records=[]
    for sensor in range(112):
        pool,log=calibrate(sensor)
        assert pool==[sensor]
        logs.append(list(log.items()))
        if sensor<56:
            continue
        fit,test=extended(prior,law,responses[pool[0]],original)
        for row in archive:
            u,v=[utilities(m,row['subset']) for m in (fit,test)]
            h=Fraction(row['winner']['h'])
            old=np.array(row['winner']['tree'])
            frozen=score(u,v,old)
            assert list(frozen[2])==row['winner']['test']
            updated=policy(u,h)
            live=score(u,v,updated)
            private=score(u,v,policy(u,Fraction(0)))
            # External selector scores actions by explicit iteration, then
            # sends only the resulting indices to the runtime.
            packet=bytes(max(range(9),key=lambda i:int(u[0,j,y,i])*h.denominator+
                             int(u[1,j,y,i])*h.numerator) for j,y in product(sites,range(2)))
            replay=np.array(list(packet)).reshape(8,2)
            assert np.array_equal(replay,updated)
            options=[frozen,live,private]
            chosen=max(range(3),key=lambda k:options[k][1][0])
            j=live[0]
            totals['uses_new_on_path']+=int(8 in updated[j])
            totals['new_and_positive_h']+=int(8 in updated[j] and h>0)
            totals['first_changed']+=int(j!=frozen[0])
            totals['founder_fit_fell']+=int(live[1][0]<frozen[1][0])
            totals['partner_deploy_fell']+=int(live[2][1]<frozen[2][1])
            records.append([sensor,row['subset'],str(h),frozen[0],j,chosen,
                            *[list(map(int,s[2])) for s in options]])
            for label,s in zip(['frozen','live','private','selector'],options+[options[chosen]]):
                scores.setdefault(label,np.zeros(2,dtype=np.int64))[:] += s[2]
    return dict(den=int(4*law.sum()),scores={k:(v/(len(records)*4*law.sum())).tolist() for k,v in scores.items()},
                counts=totals,logs=logs,rows=records)
if __name__=='__main__':
    (HERE/'results.json').write_text(json.dumps(run()))
