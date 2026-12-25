"""Efficient bilateral-trade transfers conditional on an independently measured seller signal."""
from fractions import Fraction as F
import json
N=8
C=[F(j,N) for j in range(N)]
V=[F(2*i+1,2*N) for i in range(N)]

def envelope(weights):
    mass=sum(weights)
    js=[j for j,w in enumerate(weights) if w]
    p=[w/mass for w in weights]
    qb=[sum(p[j] for j in js if C[j]<v) for v in V]
    qs=[F(N-j,N) for j in js]
    ub=[F(0)]
    for i in range(1,N): ub.append(ub[-1]+(V[i]-V[i-1])*qb[i-1])
    us=[F(0)]*len(js)
    for k in reversed(range(len(js)-1)):
        us[k]=us[k+1]+(C[js[k+1]]-C[js[k]])*qs[k+1]
    charges=[v*q-u for v,q,u in zip(V,qb,ub)]
    pay=[C[j]*q+u for j,q,u in zip(js,qs,us)]
    assert all(ub[i]>=V[i]*qb[k]-charges[k] for i in range(N) for k in range(N))
    assert all(us[i]>=pay[k]-C[js[i]]*qs[k] for i in range(len(js)) for k in range(len(js)))
    return sum(p[j]*r for j,r in zip(js,pay))-sum(charges)/N

def experiment(e):
    net=need=regret=F(0)
    for signal in range(N):
        weights=[(1-e if j==signal else e/(N-1))/N for j in range(N)]
        gap=envelope(weights)
        net+=sum(weights)*gap
        need+=sum(weights)*max(0,gap)
        price=C[signal]+F(1,32)
        for j,w in enumerate(weights):
            for v in V:
                if v>C[j] and not C[j]<=price<=v:
                    regret+=w*(v-C[j])/N
    if e>0: assert net==F(33,256)
    return dict(error=str(e),signed_gap=str(net),no_cross_subsidy_need=str(need),posted_price_regret=str(regret))
if __name__=='__main__':
    print(json.dumps([experiment(e) for e in (F(0),F(1,1000000),F(1,100),F(1,8))],indent=2))
