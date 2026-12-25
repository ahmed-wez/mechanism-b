"""Replay the funded table, correlated renewals, and strategic withdrawal after a false bid."""
import json
from pathlib import Path
from fractions import Fraction as F
from itertools import product

N=8
V=[F(2*i+1,16) for i in range(N)]
C=[F(j,8) for j in range(N)]
table=json.loads(Path(__file__).with_name('payments.json').read_text())
fee=F(table['fee'])
price={tuple(map(int,key.split(','))):F(x) for key,x in table['payment_table'].items()}

def utility(agent,i,j,l,copy=False):
    a,b=(l,j) if agent=='buyer' else (i,l)
    if a<b:return F(0)
    p=F(j,7)
    probs=[1-p,F(0),p] if copy else [(1-p)**2,2*p*(1-p),p*p]
    paid=sum(probs[h]*price[a,b,h] for h in range(3))
    return V[i]-paid if agent=='buyer' else paid-fee-C[j]

def run():
    worst=F(1);rho=F(1);veto_gain=F(0);totals={}
    for agent in ('buyer','seller'):
        total=F(0)
        for t in range(N):
            gains=[]
            for l in range(N):
                pay=[]
                for other in range(N):
                    i,j=(t,other) if agent=='buyer' else (other,t)
                    pay.append([utility(agent,i,j,l,dup) for dup in (False,True)])
                gains.append((sum(x for x,y in pay)/N,sum(y for x,y in pay)/N,
                              sum(max(0,x) for x,y in pay)/N))
            truthful=gains[t][0]
            total+=truthful/N
            for l,(fresh,dup,veto) in enumerate(gains):
                if l==t:continue
                m=truthful-fresh
                assert m>0
                worst=min(worst,m)
                end=gains[t][1]-dup
                if end<0:rho=min(rho,m/(m-end))
                veto_gain=max(veto_gain,veto-truthful)
        totals[agent]=total
    assert sum(totals.values())==F(51,256)-F(9,16)*fee
    return dict(surpluses={k:str(v) for k,v in totals.items()},total=str(sum(totals.values())),
                margin=str(worst),correlation_first_reporting_tie=str(rho),
                selective_veto_gain=str(veto_gain))
if __name__=='__main__':print(json.dumps(run(),indent=2))
