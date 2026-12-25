"""Separate a successor from alternative lotteries using private outcomes only."""
from functools import lru_cache
from itertools import product
from pathlib import Path
import json,sys
import numpy as np
from scipy.optimize import linprog
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-181'))
from selection import outputs,worlds
# Outcome is (common success,secondary success), binary. Nontrivial upper sets:
# both succeed, common succeeds, secondary succeeds, at least one succeeds.
UP=np.array([[0,0,0,1],[0,0,1,1],[0,1,0,1],[0,1,1,1]],int)
def law(m,y,actions):
    a,b=actions
    c=m[np.arange(len(m)),a]
    good=b==y
    fail=m.sum(axis=1)-c
    return np.array([fail[~good].sum(),fail[good].sum(),c[~good].sum(),c[good].sum()],dtype=np.int64)
def solve(reference,alternatives):
    den=int(sum(reference))
    gaps=(reference-alternatives)@UP.T/den
    # Mixed upper-set indicators parameterize normalized monotone utilities, with slack
    # assigned to constant utility. Positive optimum always uses all weight.
    m=len(gaps)
    v=linprog([0]*4+[-1],A_ub=np.vstack([np.c_[-gaps,np.ones(m)],[1,1,1,1,0]]),
              b_ub=[0]*m+[1],bounds=[(0,None)]*4+[(None,None)],method='highs',options={'dual_feasibility_tolerance':1e-10,'primal_feasibility_tolerance':1e-10})
    assert v.success
    dual=-v.ineqlin.marginals[:m]
    rat=lambda x:F(float(x)).limit_denominator(10000000)
    w=list(map(rat,v.x[:4]));margin=min(sum(a*int(b) for a,b in zip(w,row)) for row in ((reference-alternatives)@UP.T))/den
    mix={int(i):rat(dual[i]) for i in np.flatnonzero(dual>1e-9)}
    assert sum(mix.values())==1 and sum(w)<=1 and min(w)>=0
    agg=[sum(p*int(alternatives[i,j]) for i,p in mix.items()) for j in range(4)]
    diff=(reference-alternatives)@UP.T
    assert min(sum(a*int(b) for a,b in zip(w,row)) for row in diff)==margin*den
    mg=[sum((int(x)-y)*int(k) for x,y,k in zip(reference,agg,row)) for row in UP]
    assert max(F(0),*mg)==margin*den
    return margin,w,mix
def fixed(n):
    st,m,h,y=outputs(n);ref=law(m,y,(h,h))
    seen={}
    for f,s in enumerate(st):
        for g in range(16):
            a=g>>(2*s)&1;b=g>>(2*s+1)&1
            if np.all(a==h) and np.all(b==h):continue
            dist=tuple(law(m,y,(a,b)))
            seen.setdefault(dist,(f,g))
    d=np.array(list(seen));names=list(seen.values())
    return ref,d,names
def pack(r,d,names):
    delta,w,mix=solve(r,d)
    single=min(max(0,*((r-x)@UP.T)) for x in d)
    return dict(delta=str(delta),best_single=str(F(int(single),sum(map(int,r)))),weights=list(map(str,w)),
                lottery=[dict(p=str(v),program=names[i],law=list(map(int,d[i]))) for i,v in mix.items()],
                reference=list(map(int,r)),distinct_laws=len(d))
def main():
    out={}
    for n in [1,2,3,4]:
        r,d,ids=fixed(n);row=pack(r,d,ids)
        _,m,h,y=worlds(n)
        hybrid=law(m,y,(h,y))
        extra=pack(r,np.vstack((d,hybrid)),ids+['retained copy'])
        out[n]={'one_bit_recurrent':row,'with_copy':extra}
        print(n,row['delta'],row['best_single'],row['weights'],len(row['lottery']),extra['delta'],flush=True)
    Path('certificates.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
