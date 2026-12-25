"""Exact joint optimization of research and pulse cost subject to zero required errors."""
from pathlib import Path
import sys,json
from itertools import permutations
from functools import lru_cache
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-175'))
from research import LAYOUT,BITS,ROOT,ACTIONS,branch,reduce_weights
from successor import transition

@lru_cache(None)
def leaf(s,j,h,require_both):
    # All eight fresh cue vectors. Baseline always reproduces them using at most
    # one pulse. Omit the pulse iff a single broadcast is surely sufficient.
    w=np.array(s);live=w>0;cost=err=0
    for y in BITS:
        target=y[live,j]
        constant=np.all(target==target[0])
        if constant and (not require_both or np.all(y[live,h]==target[0])):
            err+=int(w@(y[:,h]!=target[0]))
        else:cost+=sum(s)
    return cost,err

@lru_cache(None)
def diagnostic(s,j,h,both):
    best=None
    for q in ACTIONS:
        cost=err=0
        for e in (0,1):
            raw=branch(s,q,e);t=reduce_weights(raw)
            if t:
                c,b=leaf(t,j,h,both);g=int(raw.sum())//sum(t);cost+=g*c;err+=g*b
        if best is None or (cost,err)<best:best=(cost,err)
    return best

@lru_cache(None)
def plan(s,left,both):
    if left==0:
        prior=tuple(map(int,np.array(s)@transition))
        return tuple(map(sum,zip(*(diagnostic(prior,j,h,both) for j,h in permutations(range(3),2)))))
    best=None
    for q in ACTIONS:
        cost=err=0
        for e in (0,1):
            raw=branch(s,q,e);t=reduce_weights(raw)
            if t:
                g=int(raw.sum())//sum(t)
                c,b=plan(t,left-1,both);cost+=g*c;err+=g*b
        if best is None or (cost,err)<best:best=cost,err
    return best
if __name__=='__main__':
    from fractions import Fraction as F
    den=6*8*12*6*2*8
    out={}
    for both in (True,False):
        cost,harm=plan(ROOT,3,both)
        out[str(both)]=dict(pulses=str(F(cost,den)),errors=str(F(harm,den)))
    out['by_parent_panels']={}
    for n in range(4):
        d=6*2**n*12*6*2*8
        out['by_parent_panels'][n]={str(b):[str(F(v,d)) for v in plan(ROOT,n,b)] for b in (False,True)}
    Path('energy.json').write_text(json.dumps(out,indent=2));print(out)
