"""Physical reservation before evidence, assignment rules, independent retained supplier."""
from math import comb
from functools import lru_cache
from fractions import Fraction as F
import json
N=15
@lru_cache(None)
def binomial(n,p):
    return tuple((k,F(comb(n,k))*p**k*(1-p)**(n-k)) for k in range(n+1))
def markets(r,rule):
    if rule=='fixed':
        for k,p in binomial(N-r,F(3,8)):
            yield p,k+F(N-r-k,5)
        return
    for k,p in binomial(N,F(3,8)):
        h=k+F(N-k,5)
        if rule=='high_evidence': priority=min(r,k)
        elif rule=='low_evidence': priority=max(0,r-(N-k))
        elif rule=='binding_orders':
            residual=sum(w*max(0,k+j-r) for j,w in binomial(N-k,F(1,5)))
            yield p,residual
            continue
        else:raise ValueError(rule)
        yield p,h-priority-F(r-priority,5)
def outcomes(r,rule,fee):
    rent=loss=price_up=low_excluded=F(0)
    for p,h in markets(r,rule):
        advantage=3*h-2*(N-r)-fee
        if advantage>0:
            rent+=p*advantage;loss+=p*h;price_up+=p
            low_excluded+=p*(N-r-h)
    return dict(rent=rent,loss=loss,price_up=price_up,excluded=low_excluded)
def study(fee):
    outside=outcomes(0,'fixed',fee)
    rows=[]
    for rule in ['fixed','high_evidence','low_evidence','binding_orders']:
        for r in range(N+1):
            v=outcomes(r,rule,fee)
            premium=max(F(0),outside['rent']-v['rent'])
            rows.append(dict(rule=rule,r=r,**{k:str(x) for k,x in v.items()},premium=str(premium),
                recipient_net=str(F(15,32)-v['loss']-premium)))
            assert v['loss']>=0 and 0<=v['price_up']<=1
            if r==N:assert not v['price_up']
    return rows
if __name__=='__main__':
    print(json.dumps({str(f):study(f) for f in [F(0),F(59,100),F(3,5)]},indent=2))
