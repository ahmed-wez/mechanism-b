"""Audit inherited policy semantics outside the reversible amendment family."""
from itertools import product
from pathlib import Path
import json
from fractions import Fraction as F
from functools import lru_cache
from inheritance import state,answer,QUERIES,learn,equivalent,allow
from diagnosis import W,truth,initial
def audit():
    actual=((1,0,2),(0,2,1));fit,log=learn(actual)
    allrules=list(product(product(range(3),repeat=3),repeat=2))
    survivors=[r for r in allrules if sum(answer(r,QUERIES[q])!=v for q,v in log)<=1]
    fresh=list(product(range(2),repeat=4))
    predictions={tuple(state(r,w) for w in fresh) for r in survivors}
    harmful=[]
    for r in survivors:
        count=sum(allow(1,b,c,state(fit,w)) and not allow(1,b,c,state(r,w))
                  for w in fresh for b,c in product(range(2),repeat=2))
        harmful.append(count)
    # Look for a fresh standard-case judgment whose truthful decision differs.
    rival=survivors[harmful.index(max(harmful))]
    witness=next(((w,b,c) for w in fresh for b,c in product(range(2),repeat=2)
                  if answer(fit,(w,b,c))!=answer(rival,(w,b,c))),None)
    # Redesign under arbitrary deterministic transitions on the same three named mandates.
    # Only seek enough evidence to certify the inherited predictor; choose a test that reduces
    # unresolved rivals efficiently, and reject on any out-of-library transcript.
    cases=[q for q in QUERIES]
    live={r:sum(answer(r,QUERIES[q])!=v for q,v in log) for r in survivors}
    extra=[]
    while any(not equivalent(r,fit) for r in live):
        def rank(q):
            # Rank both outcomes. Equivalent encodings are harmless at termination.
            mass=[]
            for y in (0,1):
                mass.append(sum(max(0,2-n-int(answer(r,q)!=y)) for r,n in live.items()))
            return max(mass),len(q[0])
        q=min(cases,key=rank);y=answer(actual,q);extra.append([q,y])
        live={r:n+int(answer(r,q)!=y) for r,n in live.items() if n+int(answer(r,q)!=y)<=1}
        assert len(extra)<100
    assert all(equivalent(r,actual) for r in live)
    # Separation between learning a norm and assigning it terminal weight.
    ws=[w for w in W if initial(w)==0]
    @lru_cache(None)
    def cheapest(ids):
        if len({W[i][0] for i in ids})==1:return F(0),None
        best=(F(3),'fixture')
        for t in ('V00','V01','V10','trace','G00','G01','G10'):
            parts=[tuple(i for i in ids if truth(W[i],t)==b) for b in (0,1)]
            if not all(parts):continue
            cost=(2 if t=='trace' else 4 if t[0]=='G' else 1)+sum(F(len(v),len(ids))*cheapest(v)[0] for v in parts)
            if cost<best[0]:best=cost,t
        return best
    value,first=cheapest(tuple(i for i in range(len(W)) if W[i] in ws))
    assert value==F(5,2)
    out=dict(arbitrary_survivors=len(live),before_validation=len(survivors),held_sequences=len(predictions),
             max_false_releases=max(harmful),rival=rival,witness=witness,extra=extra,
             zero_slip_owner_cost=str(value),first=first)
    print(out);Path('audit.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':audit()
