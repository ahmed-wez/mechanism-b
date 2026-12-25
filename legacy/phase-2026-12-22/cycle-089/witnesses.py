"""Learn from posted tariffs and anonymous sales; check a one-sided transfer guarantee."""
from fractions import Fraction as F
from math import comb
import json
from qualification import states,returns
from incentives import rent,C

def binomial(n,p):
    return [(j,comb(n,j)*p**j*(1-p)**(n-j)) for j in range(n+1)]
def outsider_interval(m,f):
    lo=hi=truth=F(0)
    for k,pk,_,d in states(m):
        if d<=f:continue
        for i,pi in binomial(m-k,F(1,5)):
            for j,pj in binomial(15-m,F(1,2)):
                purchased=k+i+j
                lower=max(0,purchased-m); upper=min(15-m,purchased-k)
                assert lower<=j<=upper
                for_total=pk*pi*pj/(15-m)
                lo+=for_total*lower; hi+=for_total*upper;truth+=for_total*j
    assert truth==returns(m,f)['outsider_loss']
    return [str(v) for v in (lo,truth,hi)]
def one_sided(T,limit):
    # n chosen large enough that the worst low-cost seller strictly prefers rejection.
    p=returns(15,F(0))['high']
    n=next(n for n in range(1,1000) if n>T*p and n*(limit-C)>T*rent(C))
    cutoff=n*C+T*rent(C)
    return dict(n=n,bonus=str(n*F(15,2)+cutoff),worst_approval_boundary=str(cutoff/n))
def run():
    T=16
    f=F(59,100)
    # Compare two observable live pilot prices on the unshifted pivotal event.
    current=C-f
    future=T*rent(f)
    return dict(intervals={f'{m}/{fee}':outsider_interval(m,fee) for m in (7,14) for fee in (F(59,100),C)},
                deceptive_quote=dict(current_extra=str(current),future_extra=str(future)),
                cautious=one_sided(T,F(7,10)))
if __name__=='__main__':print(json.dumps(run(),indent=2))
