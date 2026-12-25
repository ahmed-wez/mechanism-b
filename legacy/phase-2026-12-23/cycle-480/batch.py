"""Pathwise comparison of actions under uncertain linkage in an inherited scientific archive."""
from itertools import combinations,permutations
from pathlib import Path
from collections import Counter
from functools import cache
import json
import numpy as np

HERE=Path(__file__).resolve().parent
prior=HERE.parent/'cycle-479'
def reference():
    table={}
    for row in (prior/'airfoil_self_noise.dat').read_text().splitlines():
        f,*c,y=row.split()
        from decimal import Decimal
        table.setdefault(tuple(map(Decimal,c)),{})[int(Decimal(f))]=int(1000*Decimal(y))
    grid=json.loads((prior/'specialists.json').read_text())['grid']
    keys=sorted(k for k,row in table.items() if set(grid)<=row.keys())
    parent=json.loads((prior/'specialists.json').read_text())['train_runs']
    sites=json.loads((prior/'scientific-method.json').read_text())['reads']
    ids=np.random.default_rng(480).permutation([i for i in range(len(keys)) if i not in parent])
    values={int(i):[table[keys[i]][grid[j]] for j in sites] for i in ids}
    return list(map(int,ids)),values,[grid[j] for j in sites]

def identify(rows,columns):
    # One approval on each selected port. Positive gain is an immediate accounting
    # credit; negative gain a debit. No reward for performing a calibration.
    n=len(rows)
    worlds=list(permutations(range(n)))
    pay=np.array([[125000-rows[t][columns[j]] for j,t in enumerate(w)] for w in worlds])
    veto=tuple(j for j in range(n) if pay[:,j].min()<0)
    masksets=[s for k in range(len(veto)+1) for s in combinations(veto,k)]
    def describe(s):
        gains=pay[:,s].sum(axis=1)
        damage=(pay[:,s]<0).sum(axis=1)
        return int(gains.min()),int(damage.min()),int(damage.max())
    # Highest guaranteed gain. Ties prefer fewer overrides.
    best=max(masksets,key=lambda s:(describe(s)[0],-len(s)))
    harmful=[s for s in masksets if describe(s)[0]>0 and describe(s)[1]>0]
    forced=max(harmful,key=lambda s:(describe(s)[0],-len(s)),default=())
    return dict(veto=veto,best=best,best_stats=describe(best),forced=forced,
                forced_stats=describe(forced),grand=describe(veto)),pay,worlds

def sequencing(pay,subset):
    # For a fixed required portfolio compute the least initial cash that permits
    # all approvals. After each action the exact realized margin is observable.
    @cache
    def reserve(w,remaining):
        if not remaining:return 0
        def required(j):
            after=tuple(k for k in remaining if k!=j)
            partitions={v:tuple(i for i in w if pay[i,j]==v) for v in set(pay[list(w),j])}
            return max(0,max(reserve(child,after)-int(v) for v,child in partitions.items()))
        return min(map(required,remaining))
    return reserve(tuple(range(len(pay))),tuple(subset))

def run():
    ids,values,freq=reference()
    jobs=[]
    for i in range(0,len(ids)-3,4):
        group=ids[i:i+4]
        for cols in combinations(range(len(freq)),4):
            r,pay,worlds=identify([values[k] for k in group],cols)
            jobs.append(dict(group=group,cols=cols,**r,reserve=sequencing(pay,r['forced'])))
    with_gain=[j for j in jobs if j['best_stats'][0]>0]
    forced=[j for j in jobs if j['forced']]
    out=dict(frequencies=freq,unused=ids[len(ids)//4*4:],menus=len(jobs),
             any_guarantee=len(with_gain),certain_harm=len(forced),
             all_veto_forced=sum(len(j['veto'])==4 for j in forced),
             subset_only=sum(j['grand'][0]<=0 for j in forced),
             jobs=jobs)
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2))
