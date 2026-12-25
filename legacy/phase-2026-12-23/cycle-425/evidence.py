"""Bayes planning and constraint generation for multiple independent pilot panels."""
from frontier import run,laws,TABLES,here
from scipy.optimize import linprog
import numpy as np,json
row=run(3,2)
P=row['delta']+row['private_baseline']
W=P-row['fp']
prob=TABLES.T@laws.T
def oracle(mu,depth,criterion):
    if depth==0:
        j=np.argmax(np.round(criterion@mu,13))
        return P[j],criterion[j]
    best=None
    for s,r in enumerate(prob):
        p0,w0=oracle(mu*(1-r),depth-1,criterion)
        p1,w1=oracle(mu*r,depth-1,criterion)
        p=(1-r)*p0+r*p1
        w=(1-r)*w0+r*w1
        score=round(float(mu@w),13)
        if best is None or score>best[0]:best=score,p,w
    return best[1:]
def bound(h,depth):
    # Each constraint is an actually feasible policy; omitted policies are separated by the oracle.
    cuts=[np.zeros(3)]
    for _ in range(100):
        r=linprog([0,0,0,1],A_ub=np.column_stack((cuts,-np.ones(len(cuts)))),b_ub=np.zeros(len(cuts)),
                  A_eq=[[1,1,1,0]],b_eq=[1],bounds=[(0,1)]*3+[(None,None)])
        mu=r.x[:3]
        new=oracle(mu,depth,P)[0]-h
        hi=float(mu@new)
        if hi-r.fun<=1e-8:
            mix=-r.ineqlin.marginals
            assert abs(min(mix@np.array(cuts))-r.fun)<1e-7
            return r.fun,hi,mu,len(cuts)
        cuts.append(new)
    raise AssertionError('no closure')
for depth in range(4):
    h,_=oracle(np.ones(3)/3,depth,W)
    lo,hi,mu,n=bound(h,depth)
    print(depth,'lower/upper',lo,hi,'prior',mu,'rows',n,'separate',P.max(axis=0)-h)
    if depth==1:
        ref=next(r for r in json.loads((here/'pilot.json').read_text()) if r['t']==3 and r['k']==2)
        assert np.allclose(h,ref['P']) and np.isclose(lo,ref['uniform'])
