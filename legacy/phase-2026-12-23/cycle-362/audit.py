"""Conic separations for private per-record gradients at an auditor-chosen checkpoint."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.optimize import linprog
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-361'))
from weights import data,design,prior
def separation(g,v):
    # max d.v subject to d.g_i <= 0 and ||d||_1 <= 1: distance in infinity norm.
    d=len(v)
    linear=np.r_[v,-v]
    mat=np.vstack([np.column_stack([g,-g]),np.ones(2*d)])
    ans=linprog(-linear,A_ub=mat,b_ub=np.r_[np.zeros(len(g)),1],bounds=(0,None),method='highs')
    assert ans.success
    witness=ans.x[:d]-ans.x[d:]
    assert np.max(g@witness)<2e-6
    return float(max(0,witness@v)),witness
def trial(X,y,w):
    p=y[:,1];m=p+w*(y[:,0]-p)
    threshold=1e-7
    candidates=[]
    private=np.linalg.lstsq(X,p,rcond=None)[0]
    for i,(x,t) in enumerate(zip(X,m)):
        same=np.max(abs(X-x),axis=1)<1e-12
        lo,hi=p[same].min(),p[same].max()
        gap=max(lo-t,t-hi)
        if gap>threshold:candidates.append((gap,i,lo,hi))
    # Pick the strongest label-range discrepancy before optimizing any checkpoint.
    if not candidates:return dict(eligible=0,n=len(p))
    gap,i,lo,hi=max(candidates)
    x=X[i];t=m[i]
    mid=(t+(hi if t>hi else lo))/2
    base=np.zeros(X.shape[1]);base[0]=mid
    same=np.max(abs(X-x),axis=1)<1e-12
    rng=np.random.default_rng(362)
    # Construct a support witness direction, using only feature geometry to improve conditioning.
    directions=rng.normal(size=(512,X.shape[1]))
    directions-=np.outer(directions@x/(x@x),x)
    directions/=np.linalg.norm(directions,axis=1)[:,None]
    products=X@directions.T
    size=np.max(abs((p[~same,None]-mid)/products[~same]),axis=0)
    j=int(np.argmin(size))
    extreme=base+directions[j]*(1+size[j])
    assert np.min(((X@extreme-p)*(X@directions[j]))[~same])>0
    stats={}
    for name,theta in [('midpoint',base),('private_fit',private),('extreme',extreme)]:
        g=X*((X@theta-p)[:,None]);v=x*(x@theta-t)
        delta,d=separation(g,v)
        stats[name]=dict(distance=delta,range=[min(X@theta),max(X@theta)],
                         witness_violation=max(0,float(max(g@d))),target_value=float(d@v))
    assert stats['extreme']['distance']>1e-7
    return dict(eligible=len(candidates),n=len(p),gap=gap,stats=stats,
                matching_rows=int(sum(same)),target=t,private_range=[lo,hi])
if __name__=='__main__':
    a,f=data(sys.argv[1]);out=[]
    for k,r in enumerate(prior):
        for t,w in enumerate([r['parent']['weight'],r['child']['renewed_objective']['weight']]):
            X,y=design(a,t);out.append(trial(X[f==k],y[f==k],w))
    print(json.dumps(out,indent=2))
