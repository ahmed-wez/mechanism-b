"""Search experimental contracts with operator-specific unobserved preferences."""
from itertools import product
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog
ROOT=Path(__file__).resolve().parent
def solve(assisted,margin):
    roles=['operator lifts','relief takes over']
    if assisted:roles.append('operator guides relief')
    actions=[None]+list(product(range(2),roles))
    n=len(actions)
    def row(report,f):
        r=np.zeros(2*n+2)
        r[report*n:(report+1)*n]=[f(a) if a else 0 for a in actions]
        return r
    def hours(s,a):return 1+4*(a[0]!=s)
    def personal(s,report,k,b,u):
        v=-row(report,lambda a:k+b*(a[0]==0)+(u[a[0]] if a[1]!='relief takes over' else 0)
               +hours(s,a)*(a[1]=='operator lifts'))
        v[2*n+report]=1
        return v
    eq=[];ub=[];bound=[]
    for r in range(2):
        v=np.zeros(2*n+2);v[n*r:n*(r+1)]=1;eq.append(v)
    for s,k,b,u0,u1 in product(range(2),(-8,8),(-8,8),(-4,4),(-4,4)):
        native=personal(s,s,k,b,(u0,u1))
        ub.extend([personal(s,1-s,k,b,(u0,u1))-native,-native]);bound.extend([-margin,0])
    obj=sum(row(s,lambda a:hours(s,a)/2) for s in (0,1))
    lp=linprog(obj,A_eq=eq,b_eq=[1,1],A_ub=ub,b_ub=bound,bounds=[(0,1)]*(2*n)+[(0,64)]*2)
    if not lp.success:
        assert lp.status==2
        return None
    return dict(work=lp.fun,actions=actions,menu=lp.x[:2*n].reshape(2,n).tolist())
if __name__=='__main__':
    out={str((a,m)):solve(a,m) for a,m in product((False,True),(.5,1,2,2.25))}
    for m in (.5,1,2):
        assert out[str((False,m))] is None and abs(out[str((True,m))]['work']-1.5*m)<1e-8
    (ROOT/'role.json').write_text(json.dumps(out,indent=2))
    print({k:None if not v else v['work'] for k,v in out.items()})
