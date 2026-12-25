"""Exact best three-step learner when a clock can select a different update table per step."""
from itertools import product
from pathlib import Path
from fractions import Fraction as F
import json
import numpy as np
from selection import worlds,score

def run():
    n=3
    hist,m,h,y=worlds(n);hist=np.array(hist);mass=m.sum(axis=1)
    seen=set();best=-1;any_off=False;example=None
    for f0 in range(16):
        prev=f0>>np.arange(4)&1
        for f1 in range(256):
            s1=f1>>(4*prev[:,None]+np.arange(4))&1
            key=s1.tobytes()
            if key in seen:continue
            seen.add(key)
            idx=4*s1[hist[:,0],hist[:,1]]+hist[:,2]
            private=np.zeros((8,2,2),np.int64)
            for k in range(8):
                on=idx==k
                private[k,0]=7*m[on].sum(axis=0)
                private[k,1]=[mass[on&(y==a)].sum() for a in (0,1)]
            for g in range(16):
                scores=np.stack([private[:,0,g>>(2*s)&1]+private[:,1,g>>(2*s+1)&1] for s in (0,1)])
                val=int(scores.max(axis=0).sum())
                if val<best:continue
                if val>best:best=val;any_off=False
                final=scores[1]>scores[0];state=final[idx].astype(int)
                off=any(np.any(((g>>(2*state+r))&1)!=h) for r in [0,1])
                ties=scores[1,idx]==scores[0,idx]
                off|=any(np.any(ties&(((g>>(2*(1-state)+r))&1)!=h)) for r in [0,1])
                any_off|=off
                if off or example is None:example=[f0,f1,int(sum(int(v)<<i for i,v in enumerate(final))),g,val]
    den=8*64**n
    # Always save an actual best witness, including a canonical witness if no tied override wins.
    if example[-1]!=best:
        V,A,D=score(3);i,j=map(int,np.argwhere(V==V.max())[0])
        example=[i&15,i,i,j,int(V[i,j])]
    f0,f1,f2,g,v=example
    s=f0>>hist[:,0]&1;s=f1>>(4*s+hist[:,1])&1;s=f2>>(4*s+hist[:,2])&1
    a=g>>(2*s)&1;b=g>>(2*s+1)&1
    assert int((7*m[np.arange(len(hist)),a]+mass*(b==y)).sum())==v==best
    result=dict(prefix_encodings=len(seen),value=str(F(best,den)),off_optimal=bool(any_off),program=example[:4])
    Path('clocked.json').write_text(json.dumps(result,indent=2));print(result)
if __name__=='__main__':run()
