"""Exact station replay and optimal adaptive diagnosis of a two-purpose reporting rule."""
import csv
import json
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import product
from pathlib import Path

def read_rows(station='heathrow'):
    with Path(__file__).with_name(station+'.csv').open() as f:
        return {(int(r['year']),int(r['month'])): {k:Fraction(r[k].rstrip('*')) for k in ('tmax','rain')}
                for r in csv.DictReader(f)}

def above(rows,quantity,y,m,first):
    normal=sum(rows[t,m][quantity] for t in range(first,first+30))/30
    return int(rows[y,m][quantity]>normal),normal

def diagnostic(training, target, inherited=None):
    # A candidate maps (historical, current-service) to two independently chosen periods.
    hypotheses=list(product(range(3), repeat=2))
    queries=[(job,p) for job in training for p in (0,1)]
    def prediction(h,q):
        job,p=q
        return training[job][hypotheses[h][p]]
    def signature(h):
        return tuple(bits[hypotheses[h][p]] for bits in target.values() for p in (0,1))
    @lru_cache(None)
    def plan(version):
        if len({signature(h) for h in version})==1:
            return 0,None
        best,qbest=float('inf'),None
        for q in queries:
            children=[tuple(h for h in version if prediction(h,q)==bit) for bit in (0,1)]
            if not all(children): continue
            depth=1+max(plan(v)[0] for v in children)
            if depth<best: best,qbest=depth,q
        return best,qbest
    version=tuple(range(len(hypotheses))) if inherited is None else tuple(hypotheses.index(tuple(h)) for h in inherited)
    depth=plan(version)[0]
    trace=[]
    while plan(version)[1] is not None:
        q=plan(version)[1]
        answer=training[q[0]][(0,2)[q[1]]]  # Emulated review under transcribed WMO scopes
        trace.append([*q,answer])
        version=tuple(h for h in version if prediction(h,q)==answer)
    assert all(signature(h)==signature(hypotheses.index((0,2))) for h in version)
    return dict(worst_case_queries=depth,trace=trace,survivors=[hypotheses[h] for h in version])

def run():
    rows=read_rows()
    jobs={}
    results={}
    for k in ('tmax','rain'):
        counts=Counter()
        cases=[]
        for y in range(2021,2026):
            for m in range(1,13):
                data=[above(rows,k,y,m,start) for start in (1961,1981,1991)]
                bits=tuple(bit for bit,norm in data)
                jobs[f'{k}-{y}-{m:02}']=bits
                counts[f'{bits[0]}{bits[2]}']+=1
                if bits[0]!=bits[2]:
                    cases.append(dict(month=f'{y}-{m:02}',value=float(rows[y,m][k]),
                                      historical=round(float(data[0][1]),4),
                                      recent=round(float(data[2][1]),4)))
        results[k]=dict(patterns=dict(sorted(counts.items())),disagreements=cases)
    # Temperature training, later rainfall intervention. Target uses unlabeled possible
    # physical comparisons only. No true task-specific choice enters strategy selection.
    training={k:v for k,v in jobs.items() if k.startswith('tmax') and int(k[5:9])<=2023}
    target={k:v for k,v in jobs.items() if k.startswith('rain') and int(k[5:9])>=2024}
    return dict(replay=results,diagnosis=diagnostic(training,target),target_size=len(target))
if __name__=='__main__': print(json.dumps(run(),indent=2))
