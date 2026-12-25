"""Search portfolios over full contingent scientific plans, at fixed case frequencies."""
from pathlib import Path
from itertools import product
from fractions import Fraction as F
import sys,json
import numpy as np
from scipy.optimize import minimize,linprog
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-340'))
from experiment import data
plans=list(product(range(2),repeat=5))
menus=((0,2),(1,3))
def cases(y,threshold,shared):
    # Define the operating score at integer hundredth resolution before pooling.
    v=np.rint(100*y).astype(int)
    rows=[]
    for p in plans:
        bits=(y[:,p[0],0]>=threshold[p[0]]).astype(int)
        due=[]
        for c,menu in enumerate(menus):
            actions=np.array(menu)[np.array(p)[1+2*c+bits]]
            due.append(v[:,p[0]]+v[np.arange(len(y)),actions])
        rows.append(2*np.concatenate(due) if shared else due[0]+due[1])
    return np.stack(rows)
def hedge(pr):
    fac=1+pr/200
    def fn(x):return -np.log(x@fac).mean()
    def grad(x):return -(fac/(x@fac)).mean(1)
    res=minimize(fn,np.ones(32)/32,jac=grad,bounds=[(0,1)]*32,
        constraints=[dict(type='eq',fun=lambda x:x.sum()-1,jac=lambda x:np.ones(32))],
        method='SLSQP',options={'ftol':1e-14,'maxiter':1000})
    x=np.maximum(res.x,0);x/=x.sum()
    gap=float(max((fac/(x@fac)).mean(1))-1)
    assert gap<2e-6
    return x,gap
def dominate(pr,h):
    ref=pr[h]
    cuts=[];limits=[]
    for iteration in range(1000):
        opt=linprog(-pr.mean(1),A_ub=cuts or None,b_ub=limits or None,
                    A_eq=[np.ones(32)],b_eq=[1],bounds=(0,None),method='highs')
        assert opt.success
        candidate=opt.x@pr
        violations=0
        for t in np.unique(ref):
            subset=candidate<t
            rhs=np.maximum(t-ref,0).sum()
            if ((t-candidate)*subset).sum()>rhs+1e-7:
                cuts.append(-pr[:,subset].sum(1))
                limits.append(float(rhs-t*subset.sum()))
                violations+=1
        if violations==0:return opt.x,len(cuts)
    raise RuntimeError('cut budget exceeded')
def run(path):
    a,f=data(path); out=[]
    for k in range(3):
        tr=a[f==k];te=a[f==(k+2)%3]
        threshold=np.median(tr[:,:2,0],axis=0)
        for shared in (False,True):
            train=cases(tr,threshold,shared);test=cases(te,threshold,shared)
            h,p=train.mean(1).argmax(0)
            pr=train[:,:,1]
            logbest=int(np.log1p(pr/200).mean(1).argmax())
            x,gap=hedge(pr)
            w,ncuts=dominate(pr,h)
            def measure(weights,world):
                z=np.einsum('p,pwc->wc',weights,world)/200
                return dict(h=z[:,0].mean(),private=z[:,1].mean(),log=np.log1p(z[:,1]).mean())
            eye=np.eye(32)
            policies={'H':eye[h],'P':eye[p],'pure_growth':eye[logbest],
                      'growth_portfolio':x,'dominance_portfolio':w}
            out.append(dict(k=k,shared=shared,h=int(h),p=int(p),logbest=logbest,gap=gap,cuts=ncuts,
              policies={n:dict(weights={str(i):float(v) for i,v in enumerate(ww) if v>1e-11},
                 train=measure(ww,train),test=measure(ww,test)) for n,ww in policies.items()}))
    return out
if __name__=='__main__':
    print(json.dumps(run(sys.argv[1]),indent=2))
