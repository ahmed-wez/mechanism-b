"""Prepaid cohort budget with durable, authorized progress between investigators."""
from fractions import Fraction as F
from math import comb
import json

def unresolved(n,c,p):
    # Equivalent to c*n trials with probability p that a chain terminates.
    return sum((n-i)*comb(c*n,i)*p**i*(1-p)**(c*n-i) for i in range(n))

def main():
    a,h=F(1,2),F(1,4)
    rows=[]
    for n in (1,2,4,8,16,32,64):
        rows.append(dict(n=n,at_mean=float(unresolved(n,8,a*h)),
                         protected=float(unresolved(n,16,a*h))))
    truncations=[]
    for expiry in (F(0),F(1,3),F(1)):
        r=a/(a+(1-a)*expiry)
        for d in (4,12,24):
            cost=sum(((1-h)/r)**k/a for k in range(d))
            truncations.append(dict(expiry=str(expiry),hops=d,expected_work=float(cost),
                                    unresolved=float((1-h)**d)))
    return dict(cohorts=rows,truncated=truncations)
if __name__=='__main__':print(json.dumps(main(),indent=2))
