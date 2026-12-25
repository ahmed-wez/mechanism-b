"""Minimum interim-IR and Bayesian-IC transfers for a specified finite withdrawal allocation."""
from fractions import Fraction as F
import json

def audit(v,c,rule):
    q=[[int(rule(a,b)) for b in c] for a in v]
    buy=[F(sum(row),len(c)) for row in q]
    sell=[F(sum(col),len(v)) for col in zip(*q)]
    bu=[F(0)]
    for i in range(1,len(v)):
        bu.append(bu[-1]+(v[i]-v[i-1])*buy[i-1])
    su=[F(0)]*len(c)
    for j in reversed(range(len(c)-1)):
        su[j]=su[j+1]+(c[j+1]-c[j])*sell[j+1]
    charges=[a*x-u for a,x,u in zip(v,buy,bu)]
    receipts=[b*x+u for b,x,u in zip(c,sell,su)]
    assert all(bu[i]>=v[i]*buy[k]-charges[k] for i in range(len(v)) for k in range(len(v)))
    assert all(su[j]>=receipts[k]-c[j]*sell[k] for j in range(len(c)) for k in range(len(c)))
    gap=sum(receipts)/len(c)-sum(charges)/len(v)
    gains=sum((a-b)*q[i][j] for i,a in enumerate(v) for j,b in enumerate(c))/(len(v)*len(c))
    return gains,gap

def run():
    n=8
    v=[F(2*i+1,2*n) for i in range(n)]
    c=[F(j,n) for j in range(n)]
    records={}
    for width in (8,4,2,1):
        cases=[audit(v,c[k:k+width],lambda a,b:a>b) for k in range(0,n,width)]
        records[width]=dict(efficient_surplus=str(cases[0][0]) if len(cases)==1 else str(sum(g for g,s in cases)/len(cases)),
                            band_gaps=[str(s) for g,s in cases],
                            subsidy_if_no_cross_funding=str(sum(max(s,0) for g,s in cases)/len(cases)))
    prices=sorted(set(v+c))
    def posted(p):
        return sum(a-b for a in v for b in c if b<=p<=a)/(n*n)
    best=max(map(posted,prices))
    return dict(efficiency=records,always_withdraw_gap=str(audit(v,c,lambda a,b:True)[1]),
                best_fixed_price_surplus=str(best),one_best_price=str(next(p for p in prices if posted(p)==best)),
                pre_type_fee_interval=[str(sum(c)/n),str(sum(v)/n)])
if __name__=='__main__':print(json.dumps(run(),indent=2))
