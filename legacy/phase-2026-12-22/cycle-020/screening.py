"""Screen two private burden orientations with a voluntary performed-job menu."""
from itertools import product
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog

ROOT=Path(__file__).resolve().parent
# A report selects a lottery on null or one physical route and liable crew.
actions=[None]+list(product(range(2),('source','reserve')))
def vector(report,fn):
    v=np.zeros(12)
    for j,a in enumerate(actions):v[5*report+j]=fn(a)
    return v
def work(s,a):
    return 0 if a is None else 1+4*(a[0]!=s)
def cost(s,a,k,b):
    if a is None:return 0
    return k+b*(a[0]==0)+work(s,a)*(a[1]=='source')
def utility(s,report,k,b):
    u=-vector(report,lambda a:cost(s,a,k,b))
    u[10+report]=1
    return u
def solve(margin,invariant,bound=8):
    eq=[];rhs=[];ub=[];limits=[]
    for s in (0,1):
        eq.append(vector(s,lambda _:1));rhs.append(1)
    if invariant:
        for route in (0,1):
            marginal=lambda a:a is not None and a[0]==route
            eq.append(vector(0,marginal)-vector(1,marginal));rhs.append(0)
    for s,k,b in product((0,1),(-bound,bound),(-bound,bound)):
        u=utility(s,s,k,b)
        ub.append(utility(s,1-s,k,b)-u);limits.append(-margin)
        ub.append(-u);limits.append(0)
    obj=sum(vector(s,lambda a:work(s,a)/2) for s in (0,1))
    res=linprog(obj,A_eq=eq,b_eq=rhs,A_ub=ub,b_ub=limits,bounds=[(0,1)]*10+[(0,32)]*2)
    if not res.success:
        assert res.status==2
        return None
    eq.append(obj);rhs.append(res.fun)
    # Among labor-minimizing menus minimize the two unconditional fees.
    sol=linprog([0]*10+[1,1],A_eq=eq,b_eq=rhs,A_ub=ub,b_ub=limits,bounds=[(0,1)]*10+[(0,32)]*2)
    assert sol.success
    x=sol.x
    assert max(abs(np.array(eq)@x-rhs))<1e-6 and max(np.array(ub)@x-limits)<1e-6
    return dict(labor=res.fun,lotteries=x[:10].reshape(2,5).tolist(),fees=x[10:].tolist())
if __name__=='__main__':
    out={}
    for margin in (0,.5,1,1.5,2,2.25):
        row={name:solve(margin,inv,bound) for name,inv,bound in
             [('invariant',True,8),('bounded_nuisance',False,8),('known_baseline',False,0)]}
        target=row['invariant']
        if margin<=2:assert abs(target['labor']-1.5*margin)<1e-8
        else:assert target is None
        out[str(margin)]=row
    (ROOT/'screening.json').write_text(json.dumps(out,indent=2))
    for m,row in out.items():print(m,{k:(None if not v else round(v['labor'],6)) for k,v in row.items()})
