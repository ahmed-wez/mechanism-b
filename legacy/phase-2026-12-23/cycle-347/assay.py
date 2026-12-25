"""Find lottery probes with a strict human/private tradeoff under recipient veto."""
from pathlib import Path
import sys,json
from itertools import combinations
import numpy as np
from scipy.optimize import linprog
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-346'))
from revision import load
def outcomes(y,fallback):
    b=y[:,fallback,None]
    r=y[:,3:]
    return np.maximum(b,r),abs(r-3)*(r>b)
def probe(h,p,lam):
    # d=x-y, represented as two lotteries on a common menu of three service items.
    n=len(h);hd=np.r_[h,-h];pd=np.r_[p,-p]
    # Require both genuine (H) and mixed (H+lambda P) learners to prefer
    # opposite lotteries by margin m, in shared raw rating units.
    mat=np.vstack((np.r_[-hd,1],np.r_[hd+lam*pd,1]))
    eq=np.zeros((2,2*n+1));eq[0,:n]=eq[1,n:2*n]=1
    ans=linprog(np.r_[np.zeros(2*n),-1],A_ub=mat,b_ub=[0,0],A_eq=eq,b_eq=[1,1],
                bounds=(0,None),method='highs')
    assert ans.success
    return ans.x[:n],ans.x[n:-1],ans.x[-1]
def measure(y,fallback,x,z,mask):
    h,p=outcomes(y,fallback); h=h[mask].mean(0);p=p[mask].mean(0)
    dh=float(h@(x-z));dm=float(-(h+p/2)@(x-z))
    return dict(n=int(sum(mask)),human_gap=dh,mixed_gap=dm,distinguishes=bool(min(dh,dm)>1e-9))
def run(path):
    groups,items,digest=load(path)
    out={}
    for pop in ['all','high']:
        candidates=[]
        for f in range(3):
            y=groups[0];h,p=outcomes(y,f)
            mask=(y[:,f]>=3) if pop=='high' else np.ones(len(y),bool)
            x,z,m=probe(h[mask].mean(0),p[mask].mean(0),.5)
            candidates.append([float(m),f,x.tolist(),z.tolist()])
        m,f,x,z=max(candidates,key=lambda e:e[0]);x=np.array(x);z=np.array(z)
        stats=[];ids=[]
        for y in groups:
            mask=(y[:,f]>=3) if pop=='high' else np.ones(len(y),bool)
            stats.append(measure(y,f,x,z,mask))
            h,p=outcomes(y,f)
            margins=[probe(a,b,.5)[2] for a,b in zip(h[mask],p[mask])]
            ids.append(dict(individual_separable=int(np.sum(np.array(margins)>1e-8)),
                population_oracle=float(probe(h[mask].mean(0),p[mask].mean(0),.5)[2])))
        out[pop]=dict(all_training=candidates,fallback=f,x=x.tolist(),z=z.tolist(),fresh=stats,redesigned=ids)
    return dict(digest=digest,items=items,data=out)
if __name__=='__main__':
    print(json.dumps(run(sys.argv[1]),indent=2))
