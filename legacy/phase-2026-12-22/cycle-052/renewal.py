"""Exhaustive pure best responses and a separately evaluated mixed equilibrium."""
from fractions import Fraction as F
from itertools import product
from math import comb
import json

def pure_counts(net_cost, concern, capacity):
    n=len(net_cost)
    result=set()
    for profile in product((False,True),repeat=n):
        withdrawals=sum(profile)
        for cost,left in zip(net_cost,profile):
            others=withdrawals-left
            # Decline rather than move: save own cost, possibly lose one completion.
            advantage=cost-concern*int(others>=capacity)
            if (advantage>0)!=left:break
        else:result.add(withdrawals)
    return result

if __name__=='__main__':
    tests=0
    for n in range(1,7):
        # Types are exchangeable within cost classes, so check every composition.
        for never in range(n+1):
            for conditional in range(n+1-never):
                costs=[5]*never+[3]*conditional+[-1]*(n-never-conditional)
                for b in range(n+1):
                    predicted=min(never+conditional,max(b,never))
                    assert pure_counts(costs,4,b)=={predicted}
                    tests+=1
    n,b,x=3,1,F(1,2)
    pmf=[comb(n,s)*x**s*(1-x)**(n-s) for s in range(n+1)]
    pivotal=sum(comb(n-1,s)*x**s*(1-x)**(n-1-s) for s in range(b,n))
    assert pivotal*4==3
    print(json.dumps(dict(pure_tests=tests,mixed_pivotal=str(pivotal),
                          mixed_probability_of_missing_service=str(sum(pmf[b+1:])),
                          mixed_expected_missed=str(sum(p*max(0,s-b) for s,p in enumerate(pmf))),
                          mixed_expected_withdrawals=str(n*x)),indent=2))
