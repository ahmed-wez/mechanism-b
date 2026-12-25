"""Truthful bilateral revision when the supplier actually values the recipient's outcome."""
from fractions import Fraction as F
from itertools import product
from revision import costs
import json

def certificate(net):
    values=(2,6)
    x=[[int(v>k) for k in costs] for v in values]
    # Minimal interim buyer rents are 0,2. Supplier's utility includes lambda
    # times the buyer's physical benefit or disposable benefit net of payments.
    weight=F(1,4) if net else F(1,14)
    row=[F(1),F(4)]
    seller_rent=(3,2,1,0)
    col=[]
    for j,k in enumerate(costs):
        q=F(x[0][j]+x[1][j],2)
        g=F(sum(values[i]*x[i][j] for i in range(2)),2)
        col.append((seller_rent[j]+k*q-weight*g)/(1-weight*net))
    mean=sum(row)/2
    assert sum(col)/4==mean
    t=[[row[i]+col[j]-mean for j in range(4)] for i in range(2)]
    for i,v in enumerate(values):
        pay=[sum(v*a-b for a,b in zip(x[h],t[h]))/4 for h in range(2)]
        assert pay[i]>=0 and pay[i]==max(pay)
    for j,k in enumerate(costs):
        pay=[sum((1-weight*net)*t[i][h]+(weight*v-k)*x[i][h] for i,v in enumerate(values))/2
             for h in range(4)]
        assert pay[j]==seller_rent[j] and pay[j]==max(pay)
    cost=sum(F(costs[j]*x[i][j],8) for i,j in product(range(2),range(4)))
    return dict(target='buyer net surplus' if net else 'physical gain',weight=weight,payment=t,
                founder_cash=mean-cost,expected_buyer_surplus=F(1),sales=F(3,4))
if __name__=='__main__':
    print(json.dumps([certificate(False),certificate(True)],indent=2,default=str))
