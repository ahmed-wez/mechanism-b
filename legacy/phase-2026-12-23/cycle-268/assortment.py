"""Exact finite scientific game; distinct matched and interventional comparisons."""
import json,sys
from pathlib import Path
from itertools import combinations,product
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-259'))
from divergence import exact_physical_weights,Scientist,commission,weights
from organism import TABLES,physical

def predictions(prior,law):
    fit=np.zeros((8,8,8),dtype=np.int64)
    test=fit.copy()
    for i,j in product(range(8),repeat=2):
        mask=(1<<i)|(1<<j)
        for ans in set(v&mask for v in range(256)):
            keep=(np.arange(256)&mask)==ans
            bits=TABLES[keep]
            pred=2*(prior[keep]@bits)>prior[keep].sum()
            fit[i,j]+=prior[keep]@(bits==pred)
            test[i,j]+=law[keep]@(bits==pred)
        assert np.array_equal(fit[i,j],fit[j,i]) if j<i else True
    # Replay from the actual two readings for every positive-mass deployment world.
    for i,j in product(range(8),repeat=2):
        counter=np.zeros(8,dtype=np.int64)
        for w in np.flatnonzero(law):
            compatible=(TABLES[:,i]==TABLES[w,i]) & (TABLES[:,j]==TABLES[w,j])
            ones=prior[compatible]@TABLES[compatible]
            counter+=law[w]*(TABLES[w]==(ones*2>prior[compatible].sum()))
        assert np.array_equal(counter,test[i,j])
    return fit,test

def pay(m,subset):
    other=sorted(set(range(8))-set(subset))
    return m[:,:,list(subset)].sum(axis=2),m[:,:,other].sum(axis=2)

def select(m,subset):
    a,b=pay(m,subset)
    both=a+b
    profiles=list(product(range(8),repeat=2))
    nash=[(i,j) for i,j in profiles if a[i,j]==a[:,j].max() and b[i,j]==b[i,:].max()]
    if not nash:return None
    private=max(nash,key=lambda x:both[x])
    # A team planner maximizes the total and then takes the closest optimum
    # to the strongest decentralized equilibrium, avoiding gratuitous divergence.
    best=both.max()
    team=min((x for x in profiles if both[x]==best),key=lambda x:sum(i!=j for i,j in zip(x,private)))
    return private,team,len(nash)

def scores(m,subset,p,h):
    a,b=pay(m,subset)
    def focal(me,peer):
        return int(a[me[0],peer[1]]+b[peer[0],me[1]])
    # Each focal founder has either scientific commission with probability 1/2.
    return dict(PP=focal(p,p),HP=focal(h,p),PH=focal(p,h),HH=focal(h,h),
                BR_H=int(max(a[:,h[1]])+max(b[h[0],:])))
def mediated(fm,tm,subset,team):
    a,b=pay(fm,subset)
    constraints=[]
    for i,j in product(range(8),repeat=2):
        if i==j:continue
        row=np.zeros((8,8))
        row[i]=a[j]-a[i]
        constraints.append(row.ravel())
        row=np.zeros((8,8))
        row[:,i]=b[:,j]-b[:,i]
        constraints.append(row.ravel())
    gain=np.array(constraints)
    sol=linprog(-(a+b).ravel(),A_ub=gain,b_ub=np.zeros(len(gain)),
                A_eq=[np.ones(64)],b_eq=[1])
    assert sol.success and max(gain@sol.x)<1e-5
    dual=linprog([0]*len(gain)+[1],A_ub=np.column_stack([-gain.T,-np.ones(64)]),
                 b_ub=-(a+b).ravel(),bounds=[(0,None)]*len(gain)+[(None,None)])
    assert dual.success and abs(dual.fun+sol.fun)<1e-5
    mix=sol.x.reshape(8,8)
    if abs((a+b)[team]+sol.fun)<1e-6:
        # Use the same team-optimal correlated plan on both sides where feasible.
        identical=True
    else:
        identical=False
    def audit(m):
        a,b=pay(m,subset)
        pp=float(np.sum(mix*(a+b)))
        if identical:return dict(PP=pp,HP=pp,HH=pp)
        hp=float(a[team[0]]@mix.sum(axis=0)+b[:,team[1]]@mix.sum(axis=1))
        return dict(PP=pp,HP=hp,HH=float((a+b)[team]))
    v=audit(fm)
    assert v['HP']<=v['PP']+1e-5
    return dict(identical=identical,fit=v,test=audit(tm),support=int((mix>1e-9).sum()))

def run(prior,law):
    fm,tm=predictions(prior,law)
    rows=[]
    for rest in combinations(range(1,8),3):
        subset=(0,*rest)
        s=select(fm,subset)
        if s is None:
            a,b=pay(fm,subset)
            team=np.unravel_index(np.argmax(a+b),a.shape)
            rows.append(dict(subset=subset,missing=True,ce=mediated(fm,tm,subset,team)));continue
        p,h,n=s
        fit=scores(fm,subset,p,h)
        test=scores(tm,subset,p,h)
        assert fit['HP']<=fit['PP'] and fit['HH']>=fit['PP']
        denom=fit['HH']-fit['HP']
        threshold=F(fit['PP']-fit['HP'],denom) if denom else None
        rows.append(dict(subset=subset,ce=mediated(fm,tm,subset,h),private=p,team=h,pure_equilibria=n,
                         threshold=str(threshold) if threshold is not None else None,
                         fit=fit,test=test))
    return dict(fit_den=int(8*prior.sum()),test_den=int(8*law.sum()),rows=rows)
if __name__=='__main__':
    first=Scientist()
    costs=[commission(first,0,17001)]
    new,_=first.build()
    costs.append(commission(new,1,17002))
    new,_=new.build()
    law=exact_physical_weights()
    direct=Scientist()
    rng=np.random.default_rng(17002)
    for _ in range(16):
        w=physical(rng,1)
        rng.integers(3)
        direct.archive[w]=direct.archive.get(w,0)+1
    priors={k:weights(m) for k,m in [('reset',Scientist()),('parent',first),
                                      ('successor',new),('direct_maps',direct)]}
    priors['known_law']=law
    print(json.dumps(dict(costs=costs,runs={k:run(v,law) for k,v in priors.items()}),indent=2))
