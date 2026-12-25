"""A posted common renewal price with voluntary, individually authorized measurement."""
from fractions import Fraction as F
from math import comb
import json
PRIOR=F(1,2)
def signals(m,raw):
    if not raw:
        for h in range(m+1):
            mass=F(comb(m,h))*F(3,8)**h*F(5,8)**(m-h)
            yield mass,h+F(m-h,5)
    else:
        for h in range(m+1):
            for l in range(m-h+1):
                u=m-l-h
                mass=comb(m,h)*comb(m-h,l)*F(3,8)**(h+l)*F(1,4)**u
                yield mass,h+F(u,2)
def losses(n,m,raw=False):
    members=outsiders=F(0)
    for mass,expected in signals(m,raw):
        if 3*(expected+(n-m)*PRIOR)>2*n:
            members+=mass*(expected/m if m else 0)
            outsiders+=mass*PRIOR
    return members,outsiders
def analyze(n,g,raw=False):
    costs=[losses(n,m,raw) for m in range(n+1)]
    marginal=[g-costs[m+1][0]+costs[m][1] for m in range(n)]
    equilibria=[m for m in range(n+1) if (not m or marginal[m-1]>=0) and (m==n or marginal[m]<=0)]
    collective=[F(m,n)*(g-costs[m][0])-F(n-m,n)*costs[m][1] for m in range(n+1)]
    return dict(n=n,gain=str(g),raw=raw,join=[str(x) for x in marginal],equilibria=equilibria,
                mean_recipient_payoffs=[str(x) for x in collective],signed_loss_all=str(costs[n][0]))
if __name__=='__main__':
    print(json.dumps([analyze(n,F(1,32),raw) for raw in [False,True] for n in range(1,17)],indent=2))
