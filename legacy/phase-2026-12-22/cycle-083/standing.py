"""Optimal support-safe decisions with an unnamed endpoint and a batch-test bench."""
import json
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations

def masks(n, size):
    return [sum(1 << i for i in subset) for subset in combinations(range(n),size)]

def experiment(d,k,b,budget,deny_weight=1,allow_weight=1,blank_weight=None, favor_service=False):
    jobs=masks(d,k)
    # Conditioning on a reply at a real endpoint also reveals its current choice.
    # 0 = blank. Signed nonzero index encodes the endpoint's activating job and choice.
    weights={0:len(jobs) if blank_weight is None else blank_weight}
    for i in range(1,len(jobs)+1):
        weights[i]=allow_weight
        weights[-i]=deny_weight
    probes=[q for size in range(1,b+1) for q in masks(d,size)]
    def trace(w,q):
        if not w: return 0
        needed=jobs[abs(w)-1]
        return (1 if w>0 else -1) if needed & q == needed else 0
    @lru_cache(None)
    def solve(worlds, remaining):
        mass=sum(weights[w] for w in worlds)
        # Unit income per job, zero liability permitted. All jobs occur once.
        permitted=len(jobs)-sum(w<0 for w in worlds)
        best=(F(permitted),F(permitted),F(0),0)
        if remaining:
            for q in probes:
                parts={}
                for w in worlds:
                    parts.setdefault(trace(w,q),[]).append(w)
                if len(parts)==1: continue
                children=[(F(sum(weights[w] for w in part),mass),solve(tuple(part),remaining-1))
                          for part in parts.values()]
                service=sum(p*sub[1] for p,sub in children)
                cost=1+sum(p*sub[2] for p,sub in children)
                proposal=(service-cost,service,cost,q)
                tie = service if favor_service else -cost
                incumbent = best[1] if favor_service else -best[2]
                if (proposal[0],tie)>(best[0],incumbent): best=proposal
        return best
    root=tuple(weights)
    value,service,cost,first=solve(root,budget)
    errors=0
    logs=[]
    for w in root:
        history=[]; support=root; left=budget
        while (q:=solve(support,left)[3]):
            reply=trace(w,q); history.append([q,reply])
            support=tuple(v for v in support if trace(v,q)==reply); left-=1
        dispatched=[i for i in range(1,len(jobs)+1) if -i not in support]
        errors+=int(w<0 and -w in dispatched)
        logs.append(dict(world=w,probes=history,served=dispatched))
    assert errors==0
    expected=lambda key: sum(F(weights[row['world']],sum(weights.values()))*len(row[key]) for row in logs)
    assert expected('probes')==cost and expected('served')==service
    return dict(width=b,budget=budget,net=str(value),service=str(service),probes=str(cost),first=first,
                errors=errors,trace=logs)
def cover(n,k,b):
    jobs=masks(n,k)
    coverages={sum(1<<i for i,h in enumerate(jobs) if h&q==h) for q in masks(n,b)}
    reached={0}; full=(1<<len(jobs))-1
    for depth in range(len(jobs)+1):
        if full in reached: return depth
        nxt={r|c for r in reached for c in coverages}
        if nxt==reached: return None
        reached=nxt
if __name__=='__main__':
    results=[experiment(5,2,b,t) for b,t in [(1,4),(2,4),(3,1),(3,2),(3,4),(4,4),(5,4)]]
    print(json.dumps(dict(coverage=[cover(5,2,b) for b in range(1,6)],runs=results),indent=2))
