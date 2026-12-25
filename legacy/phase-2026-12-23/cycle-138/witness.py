"""Compile the smallest linked response moments that identify a target statistic."""
from itertools import combinations,product
import numpy as np
from scipy.optimize import linprog

def compile_target(n,fn):
    states=np.array(list(product((0,1),repeat=n)))
    target=fn(states).astype(float)
    columns=[];terms=[]
    for degree in range(n+1):
        for indices in combinations(range(n),degree):
            terms.append(indices)
            columns.append(np.prod(states[:,indices],axis=1))
        matrix=np.column_stack(columns)
        coef=np.linalg.lstsq(matrix,target,rcond=None)[0]
        if np.max(abs(matrix@coef-target))<1e-8:
            break
    prior=matrix[:,:sum(len(t)<degree for t in terms)]
    # Construct two population distributions with identical lower-depth evidence.
    constraints=np.block([[prior.T,-prior.T],[np.ones(len(states)),np.zeros(len(states))]])
    rhs=np.r_[np.zeros(prior.shape[1]),1.]
    fit=linprog(np.r_[-target,target],A_eq=constraints,b_eq=rhs,bounds=(0,None))
    assert fit.success
    p,q=np.split(fit.x,2)
    assert np.allclose(prior.T@p,prior.T@q) and np.allclose([p.sum(),q.sum()],1)
    return dict(degree=degree,terms=[(list(t),round(v,8)) for t,v in zip(terms,coef) if abs(v)>1e-8],
                max_gap=float(-fit.fun),witness=[p.tolist(),q.tolist()])

def compile_all():
    out={}
    for n in (3,4,5):
        out[n]={}
        for name,fn in [('either',lambda x:(x.max(1)==x.min(1))),('forward',lambda x:x.all(1))]:
            out[n][name]=compile_target(n,fn)
    return out
