"""Compile a successor assay allowing limited per-window replenishment."""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import json

types=[(cap,refill) for cap in range(4) for refill in range(cap+1)]+[(4,4)]
start=tuple((i,cap) for i,(cap,r) in enumerate(types))
def apply(state,q):
    groups={}
    for i,b in state:
        c,r=types[i]
        obs=min(b,q)
        groups.setdefault(obs,[]).append((i,min(c,b-obs+r)))
    return {o:tuple(s) for o,s in groups.items()}

@lru_cache(None)
def best(state,left,limit,target):
    labels={min(target,types[i][1]) for i,b in state}
    if len(labels)==1:return F(0),{'quota':labels.pop()}
    if left==0:return None
    optimum=None
    for q in range(limit+1):
        groups=apply(state,q)
        if len(groups)==1 and next(iter(groups.values()))==state:continue
        children={o:best(s,left-1,limit,target) for o,s in groups.items()}
        if None in children.values():continue
        work=q+F(1,4)+sum(F(len(groups[o]),len(state))*child[0] for o,child in children.items())
        if optimum is None or work<optimum[0]:
            optimum=work,{'jobs':q,'net_payments':{str(o):c[1] for o,c in children.items()}}
    return optimum

def main():
    learned=Path(__file__).with_name('method.json')
    previous=json.loads(learned.read_text())['on_full']
    bestcost,tree=best(start,4,4,4)
    archive=Path(__file__).with_name('refill-method.json')
    archive.write_text(json.dumps(tree,indent=2)+'\n')
    compiled=json.loads(archive.read_text())
    runs=[]
    for cap,r in types:
        b=cap; old_guess=4
        for q in previous:
            paid=min(b,q); b=min(cap,b-paid+r)
            if paid<q:old_guess=paid;break
        b=cap;node=compiled;history=[]
        while 'jobs' in node:
            q=node['jobs'];p=min(b,q);history.append([q,p])
            b=min(cap,b-p+r);node=node['net_payments'][str(p)]
        quota=node['quota'];assert quota==r
        for q in (quota,quota,quota):
            assert min(b,q)==q
            b=min(cap,b-q+r)
        runs.append(dict(capacity=cap,replenishment=r,previous=old_guess,quota=quota,tests=history))
    partial={str(limit):str(best(start,5,limit,1)[0]) for limit in (1,2,3,4)}
    return dict(equal_weight_types=len(types),gross_cost=str(bestcost),peak_one_quota_cost=partial,
                previous_overauthorizations=sum(row['previous']>row['quota'] for row in runs),runs=runs)

if __name__=='__main__':print(json.dumps(main(),indent=2))
