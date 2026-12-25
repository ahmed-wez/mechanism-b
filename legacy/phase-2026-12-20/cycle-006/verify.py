"""Optimal fixed local intervention designs in the six-site experiment."""
from pathlib import Path
from itertools import combinations,combinations_with_replacement
from functools import lru_cache
import json,sys
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'cycle-004'))
from consequence import D,loads,sites,burden,fresh
from isolation import run_arm
values=[tuple(burden(r,x) for r in D) for x in loads]
def optimal(labels):
    masks={sum(1<<i for i in sites if v[i]!=z[i]) for (v,a),(z,b) in combinations(zip(values,labels),2) if a!=b}
    essential=[m for m in masks if not any(k!=m and k&m==k for k in masks)]
    for length in range(19):
        for plan in combinations_with_replacement(sites,length):
            if all(sum((m>>i)&1 for i in plan)>=3 for m in essential):return plan
    raise ValueError('no design')
def observe(site,x,linked=False):
    alt=x[::-1]
    gap=burden(D[site],alt)-burden(D[site],x)
    off=run_arm(D[site],x,12+(0 if linked else gap),True)
    on=run_arm(D[site],x,12+gap,False)
    return off-on
def read(plan,x,linked=False):
    return [observe(i,x,linked)+(5 if j==0 else 0) for j,i in enumerate(plan)]
def compatible(plan,records):
    return [x for x,v in zip(loads,values) if sum(v[i]!=y for i,y in zip(plan,records))<=1]
if __name__=='__main__':
    plan=optimal(range(len(loads)))
    # Fixed two-depot redesign specified before running, ties retain incumbent.
    _,d=fresh()[0]; a,b=0,5
    labels=[burden(d[b],x)<burden(d[a],x) for x in loads]
    scoped=optimal(labels)
    report={'full':plan,'scoped':scoped,'edge':fresh()[0][0],'depots':[a,b]}
    for name,p in [('full',plan),('scoped',scoped)]:
        work=[];wrong=0;reversed_wrong=0
        for x in loads:
            hs=compatible(p,read(p,x))
            assert x in hs and (len(hs)==1 if name=='full' else len({labels[loads.index(y)] for y in hs})==1)
            fake=compatible(p,read(p,x,True))
            assert x[::-1] in fake
            reversed_wrong+=labels[loads.index(x[::-1])]!=labels[loads.index(x)]
            work.append(2*sum(burden(D[i],x) for i in p))
        report[name+'_work']=[min(work),max(work)]
        report[name+'_wrong_scoped_if_linked']=reversed_wrong
    (here/'verification.json').write_text(json.dumps(report,indent=2))
