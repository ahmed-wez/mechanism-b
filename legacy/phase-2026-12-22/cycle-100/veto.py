"""Necessary constraints for implementation with unobserved probes and terminal transfers."""
from fractions import Fraction as F
import json
import numpy as np
from scipy.optimize import linprog
from menu import technology,values
from commission import cost

def run():
    n=len(values);policies=[technology(x,6,cost) for x in values]
    q=[p[1] for p in policies];k=[x*a-p[0] for x,a,p in zip(values,q,policies)]
    # Retain and cancel prices in that order for each message. No bounds imposed.
    rows=[];rhs=[]
    def row():return [F(0)]*(2*n)
    def add(r,b):rows.append(r);rhs.append(b)
    def expected(r,i,scale):
        r[2*i]+=scale*(1-q[i]);r[2*i+1]+=scale*q[i]
    for i,v in enumerate(values):
        r=row();expected(r,i,1);add(r,v*q[i]) # buyer IR
        r=row();expected(r,i,-1);add(r,-k[i]) # operator IR
        if q[i]>0:
            r=row();r[2*i+1]=1;add(r,v) # no profitable on-path veto
        for j in range(n):
            if i==j:continue
            # Private operator could run j's investigation on order i.
            r=row();r[2*i]=q[i]-q[j];r[2*i+1]=q[j]-q[i];add(r,k[j]-k[i])
            # Buyer could choose j and accept, or choose j and refuse every cancellation.
            r=row();expected(r,i,1);expected(r,j,-1);add(r,v*(q[i]-q[j]))
            r=row();expected(r,i,1);r[2*j]-=1-q[j];add(r,v*q[i])
    # Find a Farkas witness. Rounding the dual directly is insufficient, as prices are unbounded.
    from sympy import Matrix
    A=np.array(rows,float);b=np.array(rhs,float)
    r=linprog(b,A_eq=np.vstack([A.T,np.ones(len(b))]),b_eq=[0]*(2*n)+[1],bounds=(0,None))
    assert r.success and r.fun<0
    support=[t for t,z in enumerate(r.x) if z>1e-9]
    matrix=Matrix([[rows[t][i] for t in support] for i in range(2*n)]+[[1]*len(support)])
    y=[F(z) for z in matrix.gauss_jordan_solve(Matrix([0]*(2*n)+[1]))[0]]
    assert min(y)>=0 and sum(y)==1
    bound=sum(rhs[t]*z for t,z in zip(support,y))
    assert bound<0 and all(sum(rows[t][i]*z for t,z in zip(support,y))==0 for i in range(2*n))
    return dict(constraints=len(rows),support=support,weights=list(map(str,y)),rhs=str(bound))
if __name__=='__main__':print(json.dumps(run(),indent=2))
