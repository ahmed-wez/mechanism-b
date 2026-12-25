"""Private outside effort followed by a funded choice of service or cash."""
from fractions import Fraction as F
from itertools import product
import json

# Type: service value, duplicate value, outside success, effort cost, liquid cash.
types=((F(2),F(1,4),F(3,4),F(21,16),F(0)),
       (F(5),F(1,2),F(1,2),F(2),F(1)))
def behavior(t,r,fee,decline):
    v,b,s,k,w=t
    if fee>w:return None
    continuation=[max(decline,b-fee),max(decline,v-fee)]
    effort_gain=s*(v+r*(continuation[0]-continuation[1]))-k
    active=effort_gain>0
    before=s*active
    assert b<fee+decline<v
    delivered=r*(1-before)
    cost=r*F(1,4)+delivered*(1-fee)+r*before*decline
    return (before,delivered,before+delivered,cost,effort_gain)
def summarize(r,f,d):
    rows=[behavior(t,r,f,d) for t in types]
    return {k:str(sum(row[i] for row in rows)/2) for i,k in enumerate(
            ('before','rescue','total','net_sponsor_cost'))}
def verify():
    checked=0
    for t,r,T in product(types,[F(i,16) for i in range(1,17)],[F(i,16) for i in range(1,81)]):
        v,b,s,k,_=t
        if b<T<v:
            row=behavior(t,r,0,T)
            assert row[-1]==s*((1-r)*v+r*T)-k
            checked+=1
    return checked
if __name__=='__main__':
    print(json.dumps(dict(baseline='5/8',checks=verify(),
                         cheap=summarize(F(1,4),0,F(3,4)),
                         preserving=summarize(F(1,4),0,F(3,2))),indent=2))
