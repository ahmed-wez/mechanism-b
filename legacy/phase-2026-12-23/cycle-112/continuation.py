"""Exact optimal learning during production, including optional assays, retained calibration and abstention."""
from fractions import Fraction as F
from functools import lru_cache
from calibration import LAWS,aim,distill,learn
import json

OFFSETS=(-4,-3,-2,-1,1,2,3,4)

def solver(null_weight,fee):
    @lru_cache(None)
    def policy(n,m,b):
        if n==0:return F(0),'stop'
        if not m:return F(4*n),'center'
        mass=m+null_weight
        if mass==1:return F(6*n),'known'
        hit=F(1,mass)
        options={'center':4+policy(n-1,m,b)[0],
                 'test_on_job':hit*6*n+(1-hit)*policy(n-1,m-1,b)[0]}
        if b:
            options['assay']=-fee+hit*6*n+(1-hit)*policy(n,m-1,b-1)[0]
        act=max(options,key=options.get)
        return options[act],act
    return policy

def build(g,d):return (g[0],g[1]+d,g[2])

def replay(g,hidden,n,b,policy,fee):
    remaining=list(OFFSETS);jobs=assays=loss=cash=0;frozen=None
    while jobs<n:
        move=policy(n-jobs,len(remaining),b)[1] if frozen is None else 'known'
        if move=='center':
            cash+=4;jobs+=1;continue
        d=frozen if frozen is not None else remaining[0]
        # Deployment always uses a compiled scalar program, on fresh, non-calibration contexts.
        x=(-3,3)[jobs%2];delta=aim(build(g,d),x)-aim(g,x)
        hit=hidden is not None and delta==hidden*x
        if move=='assay':
            assert b>0;b-=1;assays+=1;cash-=fee
        else:
            jobs+=1;cash+=6*int(hit);loss+=min(abs(delta),3)
        if hit:frozen=d
        else:remaining.remove(d)
    return dict(cash=cash,jobs=jobs,replica_assays=assays,reserve_loss=loss)

def run():
    g,log,_=learn((1,-1,1),'both')
    assert distill(g)==g
    rows=[]
    for null in (0,1,8):
        policy=solver(null,F(1))
        for n in (1,4,12):
            for b in (0,2,8):
                cases=[replay(g,h,n,b,policy,F(1)) for h in (*OFFSETS,*([None]*null))]
                means={k:sum((F(r[k],len(cases)) for r in cases),F(0)) for k in cases[0]}
                value,move=policy(n,8,b)
                assert means['cash']==value
                rows.append(dict(null_weight=null,jobs=n,vials=b,first=move,
                                 gain=value-4*n,means=means))
    return rows
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
