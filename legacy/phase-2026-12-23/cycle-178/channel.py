"""Optimize acquisition and pre-cue messages jointly, including alternate experiments."""
import json,sys
from pathlib import Path
from functools import lru_cache
from itertools import permutations,combinations
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-175'))
from research import LAYOUT,ROOT,ACTIONS
from successor import transition
from math import gcd
from fractions import Fraction as F
BOOKS=[tuple(u for u in range(1,7) if mask&(1<<(u-1)))+(7,) for mask in range(64)]
N=len(BOOKS)
# Encode lexicographic pulse and error objectives exactly in one integer.
DEN=6*8*12*6*2*8
RAD=DEN+1

@lru_cache(None)
def branches(s,q):
    i,j=q
    kids=[]
    for e in (0,1):
        v=tuple(w*(2*e if int(l[j])==i else 1) for w,l in zip(s,LAYOUT))
        g=0
        for n in v:g=gcd(g,n)
        if g:kids.append((tuple(n//g for n in v),g))
        else:kids.append((None,0))
    return tuple(kids)
@lru_cache(None)
def leaf(s,j,h):
    support=sum(1<<k for k in range(3) if any(w and l[j]==k for w,l in zip(s,LAYOUT)))
    scores={}
    for u in range(1,8):
        if support & ~u:continue
        size=u.bit_count()
        pulses=(0 if size==1 else 2*size)*sum(s)
        errors=4*sum(s) if size==1 else 2*sum(w for w,l in zip(s,LAYOUT) if not (u>>int(l[h]))&1)
        scores[u]=pulses*RAD+errors
    return np.array([min(scores[u] for u in book if u in scores) for book in BOOKS],dtype=np.int64)
def branch_values(s,q,fn):
    return sum(g*fn(t) for t,g in branches(s,q) if g)
@lru_cache(None)
def child(s,j,h):
    return np.min([branch_values(s,q,lambda t:leaf(t,j,h)) for q in ACTIONS],axis=0)
@lru_cache(None)
def parent(s,left):
    if left==0:
        w=tuple(map(int,np.array(s)@transition))
        return sum(child(w,j,h) for j,h in permutations(range(3),2))
    return np.min([branch_values(s,q,lambda t:parent(t,left-1)) for q in ACTIONS],axis=0)
def run():
    out={}
    for n in range(4):
        cost=parent(ROOT,n)
        rows=[]
        for k in range(1,8):
            val,idx=min((int(v),i) for i,v in enumerate(cost) if len(BOOKS[i])<=k)
            c,b=divmod(val,RAD);den=DEN//2**(3-n)
            rows.append(dict(symbols=k,book=BOOKS[idx],pulses=str(F(c,den)),harm=str(F(b,den))))
        out[n]=rows
    Path('results.json').write_text(json.dumps(out,indent=2));print(out[3])
if __name__=='__main__':run()
