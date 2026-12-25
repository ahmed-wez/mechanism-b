"""A cash-financed revision contract after independently measuring the precursor."""
from fractions import Fraction as F
from finance import K,V
import json
def contract(q):
    x=[[int(v>k) for k in K] for v in V]
    mix=lambda l,h:(1-q)*l+q*h
    premium=2*q
    row=[1+premium,4+premium]
    gross=F(3,4)+3*q
    # The highest-cost supplier can take its copy. Integrate the lowest compatible cost rents.
    need=[1+5*q,5*q,3*q,q]
    slack=gross-sum(need)/4
    assert slack>=0
    col=[a+slack+k*mix(x[0][j],x[1][j]) for j,(a,k) in enumerate(zip(need,K))]
    mean=mix(*row)
    assert mean==sum(col)/4
    t=[[r+c-mean for c in col] for r in row]
    for i,v in enumerate(V):
        u=[sum(v*a-b for a,b in zip(x[h],t[h]))/4 for h in range(2)]
        assert u[i]==max(u) and u[i]>=-premium
    assert mix(-premium,2-premium)==0
    for j,k in enumerate(K):
        r=[mix(t[0][h]-k*x[0][h],t[1][h]-k*x[1][h]) for h in range(4)]
        assert r[j]==max(r) and r[j]>=max(q*(6-k),2-k,0)
    return dict(q=q,premium=premium,cash=gross,profit_if_copy=q*F(15,4),
                payment=t,customer_before_enrollment=0)
if __name__=='__main__':print(json.dumps([contract(q) for q in (F(7,16),F(9,16))],indent=2,default=str))
