"""Acquired information changes bargaining order. Verify direct IC, participation and balance."""
from fractions import Fraction as F
from revision import costs,answer,study
from itertools import product
import json

def check():
    vals=(2,6)
    # Conditional on a common scheduling regime, only buyer knows its already discovered gain
    # and only founder knows its lost alternative job. Independent uniform types.
    x=[[F(v>k) for k in costs] for v in vals]
    def transfers(x):
        bq=[sum(row)/4 for row in x]
        sq=[(x[0][j]+x[1][j])/2 for j in range(4)]
        bu=[F(0),4*bq[0]]
        su=[F(0)]*4
        for j in (2,1,0):
            su[j]=su[j+1]+(costs[j+1]-costs[j])*sq[j+1]
        bp=[v*q-u for v,q,u in zip(vals,bq,bu)]
        sp=[k*q+u for k,q,u in zip(costs,sq,su)]
        return bq,sq,bu,su,bp,sp
    def expected(y):
        return sum((vals[i]-costs[j])*y[i][j] for i,j in product(range(2),range(4)))/8
    *_,bp,sp=transfers(x)
    deficit=sum(sp)/4-sum(bp)/2
    assert deficit==F(1,4)
    x[1][3]=F(3,5)
    bq,sq,bu,su,bp,sp=transfers(x)
    mean=sum(bp)/2
    assert mean==sum(sp)/4
    t=[[bp[i]+sp[j]-mean for j in range(4)] for i in range(2)]
    for i,v in enumerate(vals):
        utilities=[sum(v*z-p for z,p in zip(x[r],t[r]))/4 for r in range(2)]
        assert utilities[i]==max(utilities) and utilities[i]>=0
    for j,k in enumerate(costs):
        utilities=[sum(t[i][h]-k*x[i][h] for i in range(2))/2 for h in range(4)]
        assert utilities[j]==max(utilities) and utilities[j]>=0
    # Lagrange bound: true surplus + 1/5 times net virtual surplus, max pointwise.
    virtual_vals=(-2,6)
    virtual_costs=(0,2,7,11)
    upper=sum(max(0,v-k+F(1,5)*(virtual_vals[i]-virtual_costs[j]))
              for i,v in enumerate(vals) for j,k in enumerate(costs))/8
    assert upper==expected(x)==F(11,5)
    return dict(first_best=F(9,4),minimum_expected_subsidy=deficit,optimal=upper,
                allocation=x,payment=t,buyer_rents=bu,supplier_rents=su,
                probability_efficient_revision_lost=F(1,8)*(1-x[1][3]))
def menu():
    # Founder chooses a public strike and membership fee before recipient does research.
    # At a given strike the largest voluntary fee equals the buyer's indirect surplus.
    # Hence a founder who sets strike equal to actual cost maximizes private net receipts.
    from revision import critical_prices
    rows=[]
    for k in costs:
        ps=critical_prices()
        probes=ps+[(a+b)/2 for a,b in zip(ps,ps[1:])]+[F(k)]
        optimum=max(sum(answer(p,k)[:2]) for p in probes)
        u,r,*_=answer(F(k),k)
        assert optimum==u+r
        rows.append(dict(k=k,fee=u,strike=k,net_founder=u+r))
    return rows
if __name__=='__main__':
    print(json.dumps(dict(two_part=menu(),informed=check()),indent=2,default=str))
