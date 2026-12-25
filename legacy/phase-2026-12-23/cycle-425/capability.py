"""Matched expansion of the live scientific action set. One pilot for each architecture."""
from frontier import laws,TABLES
from fractions import Fraction as F
from frontier import raw_laws
from functools import lru_cache
from math import lcm
import numpy as np
N=[int(sum(w)) for w in raw_laws]
D=lcm(*(z*z for z in N))
target=3
# Two independent panels share a regime. Integer weights integrate out the first panel.
def design(depth,penalty):
    best=None
    for pilot in range(8):
        err=np.array([0,0])
        for ans in (0,1):
            wt=[sum((D//(n*n))*int(w[i])*int(w[TABLES[:,pilot]==ans].sum()) for n,w in zip(N,raw_laws)) for i in range(256)]
            @lru_cache(None)
            def plan(known,values,remaining):
                pos=neg=0
                for i,w in enumerate(wt):
                    if i&known==values:
                        if TABLES[i,target]:pos+=w
                        else:neg+=w
                options=[(neg,0),(0,pos)]
                if remaining:
                    for j in range(8):
                        if j==target or known&(1<<j):continue
                        a=plan(known|(1<<j),values,remaining-1)
                        b=plan(known|(1<<j),values|(1<<j),remaining-1)
                        options.append((a[0]+b[0],a[1]+b[1]))
                return min(options,key=lambda v:(penalty*v[0]+v[1],v[0]))
            # Python integers throughout (panel row i encodes site j at bit j).
            assert all(bool(TABLES[i,j])==bool(i&(1<<j)) for i in range(256) for j in range(8))
            e=plan(0,0,depth)
            err=tuple(int(a)+int(b) for a,b in zip(err,e))
        if best is None or (penalty*err[0]+err[1],err[0])<(penalty*best[0]+best[1],best[0]):
            best=err
    return tuple(F(x,3*D) for x in best)
for depth in (1,2,3):
    h=design(depth,2);p=design(depth,1)
    print(depth,'H fp/fn',list(map(float,h)),'P fp/fn',list(map(float,p)),'founder gain',float(sum(h)-sum(p)))
