"""Two published, rounded contrasts, no person-level data. Rates in hundredths."""
from fractions import Fraction as F
from itertools import product
import json

def optimal(rates, prior, reward):
    # reward[action][state]. Observe a truthful disclosure or one silence signal.
    rows=((prior[0]*rates[0]/100,0),(0,prior[1]*rates[1]/100),
          tuple(p*(100-r)/100 for p,r in zip(prior,rates)))
    return sum(max(sum(prob*u for prob,u in zip(row,action)) for action in reward) for row in rows)

def survey(d0,d1):
    low,high=1,-1
    witnesses={}
    for c0,c1 in product(range(-d0,101),range(101-d1)):
        cr=(c0,c1)
        tr=(c0+d0,c1+d1)
        # Exact correct decisions out of 200, including optimal silent action.
        def hits(r):
            return sum(r)+max(100-r[0],100-r[1])
        gap=hits(tr)-hits(cr)
        if gap<low or 'low' not in witnesses:
            low=gap
            witnesses['low']=[cr,tr]
        if gap>high or 'high' not in witnesses:
            high=gap
            witnesses['high']=[cr,tr]
    assert (low,high)==(d0,d1)
    return [str(F(low,200)),str(F(high,200)),witnesses]

if __name__=='__main__':
    sharp=survey(-20,32)
    sensitivity=[survey(lo,hi)[:2] for lo,hi in product((-21,-19),(31,33))]
    # Interior witnesses with opposite optimal founder choices at the *same* accuracy payoff.
    witnesses=[]
    for c in ((80,10),(30,50)):
        t=(c[0]-20,c[1]+32)
        vals=[optimal(r,(F(1,2),F(1,2)),((1,0),(0,1))) for r in (c,t)]
        witnesses.append(dict(control=c,treatment=t,values=list(map(str,vals))))
    print(json.dumps(dict(sharp=sharp,sensitivity=sensitivity,interior=witnesses),indent=2))
