"""Enumerate every binary revision of digit meaning; optimize when the first measurement precedes it."""
import json,sys
from pathlib import Path
from itertools import combinations
from functools import lru_cache
from scipy.optimize import linprog
from choice import load,bits,np
def matrices(x,d):
    # Index each conjunction of at most three reads by its two masks. The count
    # vector supports evaluating all digit goals without relearning the data.
    @lru_cache(None)
    def count(asked,pos):
        if not asked:return np.bincount(d,minlength=10)
        mask=np.ones(len(d),bool)
        for i in range(16):
            if asked>>i&1:mask&=(x[:,i]==bool(pos>>i&1))
        return np.bincount(d[mask],minlength=10)
    # Fix digit zero's goal bit to zero to remove duplicate complement tasks.
    goals=np.array([[(g>>i)&1 for i in range(10)] for g in range(2,1024,2)],dtype=int)
    @lru_cache(None)
    def best(asked,pos):
        n=count(asked,pos);yes=goals@n
        score=np.maximum(yes,n.sum()-yes)
        if asked.bit_count()<3:
            for i in range(16):
                b=1<<i
                if not asked&b:score=np.maximum(score,best(asked|b,pos)+best(asked|b,pos|b))
        return score
    first=np.stack([best(1<<i,0)+best(1<<i,1<<i) for i in range(16)],axis=1)
    return goals,first
def saddle(cost):
    rows,cols=cost.shape
    r=linprog([0]*cols+[1],A_ub=np.c_[cost,-np.ones(rows)],b_ub=np.zeros(rows),A_eq=[[1]*cols+[0]],b_eq=[1],bounds=(0,None),method='highs')
    assert r.success
    p=r.x[:-1];q=-r.ineqlin.marginals
    assert abs(q.sum()-1)<1e-7 and abs((cost@p).max()-(q@cost).min())<1e-7
    return dict(value=r.fun,read_mix={str(i):v for i,v in enumerate(p) if v>1e-9},goal_mix={str(2*(i+1)):v for i,v in enumerate(q) if v>1e-9})
def main(path):
    (x,d),_=load(path);g,a=matrices(x,d);opt=a.max(axis=1);regret=opt[:,None]-a
    private=sum(1<<i for i in range(5,10));p=private//2-1
    roots=np.flatnonzero(regret[p]==0).tolist();cover=None
    for k in range(1,17):
        for cs in combinations(range(16),k):
            if np.all(regret[:,cs].min(axis=1)==0):cover=cs;break
        if cover is not None:break
    out=dict(private_roots=roots,cover=cover,individual=[dict(root=i,exact=int(sum(row==0)),worst=int(row.max()),mean=float(row.mean())) for i,row in enumerate(regret.T)],
        minimax=saddle(regret),optimum=opt.tolist(),regret=regret.tolist())
    print(roots,cover,out['minimax'],min(out['individual'],key=lambda r:r['worst']),[out['individual'][i] for i in roots])
    Path('timing.json').write_text(json.dumps(out)+'\n')
if __name__=='__main__':main(sys.argv[1])
