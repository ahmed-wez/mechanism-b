"""Scientific choice of successor before a self-interested partner's probe."""
import json,sys
from fractions import Fraction
from itertools import combinations,product
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-268'))
from assortment import exact_physical_weights,weights,Scientist,commission,TABLES,physical

def tables(prior,law):
    fit=np.zeros((8,2,8,8),dtype=np.int64)
    deployed=fit.copy()
    for j,y,i in product(range(8),range(2),range(8)):
        for z in range(2):
            keep=(TABLES[:,j]==y)&(TABLES[:,i]==z)
            pred=2*(prior[keep]@TABLES[keep])>prior[keep].sum()
            fit[j,y,i]+=prior[keep]@(TABLES[keep]==pred)
            deployed[j,y,i]+=law[keep]@(TABLES[keep]==pred)
    return fit,deployed

def evaluate(subset,fit,test):
    a=fit[:,:,:,subset].sum(axis=3)
    b=fit.sum(axis=3)-a
    ta=test[:,:,:,subset].sum(axis=3)
    tb=test.sum(axis=3)-ta
    axes=np.indices((8,2))
    exact_a=a.astype(object)
    exact_b=b.astype(object)
    def score(h):
        # Smallest site breaks successor ties. The partner favors the founder
        # among its own ties, giving the zero-weight comparator the same right.
        policy=(exact_a*h.denominator+exact_b*h.numerator).argmax(axis=2)
        idx=(axes[0],axes[1],policy)
        first=a[idx].sum(axis=1)
        second=b[idx].sum(axis=1)
        best=max(range(8),key=lambda j:(second[j],first[j]))
        ties=np.flatnonzero(second==second.max())
        return dict(worst_fit=int(first[ties].min()),worst_test=int(ta[idx].sum(axis=1)[ties].min()),h=str(h),j=best,fit=[int(first[best]),int(second[best])],
                    test=[int(ta[idx][best].sum()),int(tb[idx][best].sum())],
                    tied_partner=int(sum(second==second[best])),tree=policy.tolist())
    cuts={Fraction(0),Fraction(1)}
    for j,y in product(range(8),range(2)):
        for i,k in combinations(range(8),2):
            slope=int(b[j,y,i]-b[j,y,k])
            if slope:
                x=Fraction(int(a[j,y,k]-a[j,y,i]),slope)
                if 0<x<1:cuts.add(x)
    boundaries=sorted(cuts)
    grid=sorted(cuts|{(u+v)/2 for u,v in zip(boundaries,boundaries[1:])})
    pool=[score(h) for h in grid]
    base=pool[0]
    winner=max(pool,key=lambda row:row['fit'][0])
    # A bound stochastic plan chooses a lottery for each possible first bit.
    # Off-path, a complete private plan can minimize the partner's return.
    def commitment(mask,objective):
        floor=np.where(mask,b,np.iinfo(np.int64).max).min(axis=2).sum(axis=1)
        eq=np.kron(np.eye(2),np.ones(8))
        upper=-1
        for j in range(8):
            need=max(floor[k] for k in range(8) if k!=j)
            sol=linprog(-objective[j].ravel(),A_ub=[-b[j].ravel()],b_ub=[-need],
                        A_eq=eq,b_eq=[1,1],bounds=[(0,float(allow)) for allow in mask[j].ravel()])
            if sol.success:
                upper=max(upper,-sol.fun)
            else:assert sol.status==2
        return upper
    upper=commitment(np.ones(a.shape,dtype=bool),a)
    optimal_mask=a==a.max(axis=2,keepdims=True)
    tie_only=commitment(optimal_mask,a)
    tie_test_upper=commitment(optimal_mask,ta)
    # Independent enumeration: all private-optimal replies give the same
    # founder payoff for a given j. Maximize partner payoff there and minimize
    # it elsewhere. Randomizing cannot enlarge this inducible set.
    lo=np.where(optimal_mask,b,np.iinfo(np.int64).max).min(axis=2).sum(axis=1)
    hi=np.where(optimal_mask,b,-1).max(axis=2).sum(axis=1)
    best=max(int(a[j].max(axis=1).sum()) for j in range(8) if hi[j]>=max(lo[k] for k in range(8) if k!=j))
    assert abs(best-tie_only)<1e-5
    assert upper+1e-6>=winner['fit'][0]
    # A separate private compiler runs the policy that the selected weight
    # induces, using only a table indexed by the partner's probe and reading.
    code=bytes(np.array(winner['tree'],dtype=np.uint8).ravel())
    def replay(j,m):
        v=[0,0]
        for y in range(2):
            column=m[j,y,code[2*j+y]]
            v[0]+=int(column[list(subset)].sum())
            v[1]+=int(column.sum()-column[list(subset)].sum())
        return v
    offered=[replay(j,fit) for j in range(8)]
    pick=max(range(8),key=lambda j:tuple(reversed(offered[j])))
    assert pick==winner['j'] and replay(pick,test)==winner['test']
    j0=base['j']
    # Holding the partner's original action fixed isolates the direct effect.
    held=replay(j0,fit)
    assert held[0]<=base['fit'][0]
    return dict(subset=subset,base=base,winner=winner,held=held,upper=upper,tie_only=tie_only,tie_test_upper=tie_test_upper,
                robust=max(pool,key=lambda row:row['worst_fit']),team=pool[-1],weight_cases=len(grid))
def run(prior,law):
    f,t=tables(prior,law)
    return dict(fit_den=int(4*sum(prior)),test_den=int(4*sum(law)),
                rows=[evaluate(s,f,t) for s in combinations(range(8),4)])
if __name__=='__main__':
    parent=Scientist()
    setup=[commission(parent,0,17001)]
    successor,_=parent.build()
    setup.append(commission(successor,1,17002))
    successor,packet_size=successor.build()
    direct=Scientist()
    rng=np.random.default_rng(17002)
    for _ in range(16):
        w=physical(rng,1)
        rng.integers(3)
        direct.archive[w]=direct.archive.get(w,0)+1
    law=exact_physical_weights()
    priors={k:weights(m) for k,m in [('reset',Scientist()),('parent',parent),
                                      ('successor',successor),('direct_maps',direct)]}
    priors['known_law']=law
    print(json.dumps(dict(setup=setup,packet_size=packet_size,runs={k:run(p,law) for k,p in priors.items()}),indent=2))
