"""Tight reservation premium when the same retained-copy information is available outside and inside."""
from fractions import Fraction as F
from functools import lru_cache
import json
from scipy.optimize import linprog
from stock import N,binomial
from residual import worst

@lru_cache(None)
def premium_record(k,r,j):
    states=[]
    for u,pu in binomial(r-j,F(1,5)):
        for v,pv in binomial(N-k-r+j,F(1,5)):
            J=k-j+v;K=J+j+u
            states.append((pu*pv,3*K-2*N,3*J-2*(N-r)))
    # x_s is the fraction of state s sent to the outside-high group.
    # Residual owner can optimize price in either group. These two optimized
    # residual rents enter as epigraph variables in a minimization.
    weighted_a=[p*a for p,a,b in states]; weighted_b=[p*b for p,a,b in states]
    c=[-a for a in weighted_a]+[1,1]
    rows=[weighted_b+[-1,0],[-v for v in weighted_b]+[0,-1]]
    rhs=[0,-sum(weighted_b)]
    bounds=[(0,1)]*len(states)+[(0,None),(0,None)]
    sol=linprog(c,A_ub=rows,b_ub=rhs,bounds=bounds,method='highs',
                options={'primal_feasibility_tolerance':1e-10,'dual_feasibility_tolerance':1e-10})
    assert sol.success
    # Reconstruct a feasible primal by rounding the two-dimensional splitting rule
    # on probability mass, with exact dual bounds checked to stated tolerance.
    x=[min(F(1),max(F(0),F(float(z)).limit_denominator(10**10))) for z in sol.x[:len(states)]]
    A=sum(z*v for z,v in zip(x,weighted_a));B=sum(z*v for z,v in zip(x,weighted_b))
    feasible=A-max(0,B)-max(0,sum(weighted_b)-B)
    # Exact upper bound from any dual prices of the two residual groups in [0,1].
    t1,t0=[min(F(1),max(F(0),F(float(-z)).limit_denominator(10000))) for z in sol.ineqlin.marginals]
    upper=-t0*sum(weighted_b)+sum(max(0,a+(t0-t1)*b) for a,b in zip(weighted_a,weighted_b))
    assert F(0)<=upper-feasible<F(1,1000000),(k,r,j,upper-feasible)
    return upper
def run(r,rule):
    loss=premium=F(0)
    for k,p in binomial(N,F(3,8)):
        j=min(k,r) if rule=='high' else max(0,k+r-N)
        d=[(k-j+v,w) for v,w in binomial(N-k-r+j,F(1,5))]
        loss+=p*worst(d,N-r,F(0));premium+=p*premium_record(k,r,j)
    premium=max(0,premium)
    return dict(r=r,rule=rule,premium_upper=str(premium),net_lower=str(F(15,32)-loss-premium))
if __name__=='__main__':print(json.dumps([run(r,'high') for r in range(7)],indent=2))
