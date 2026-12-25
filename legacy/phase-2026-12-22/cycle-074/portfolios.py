"""Interim rent lower bounds for one buyer who privately knows its entire portfolio."""
from fractions import Fraction as F
from itertools import product
import json
def run(n):
    types=list(product((0,1),repeat=n))
    rent={t:2*sum(t) for t in types}
    # The interim efficient allocation per task is 1/2 on a low task, one on a high task.
    # Every vector can claim any other. Evaluate its payoff at the candidate minimal rents.
    for t in types:
        for r in types:
            deviation=rent[r]+sum(4*(i-j)*(F(1,2) if j==0 else 1) for i,j in zip(t,r))
            assert rent[t]>=deviation
        for i,b in enumerate(t):
            if b:
                low=t[:i]+(0,)+t[i+1:]
                assert rent[t]==rent[low]+2
    mean=F(sum(rent.values()),len(types))
    return dict(tasks=n,expected_buyer_rent=mean,efficient_founder_cash_upper=F(9,4)*n-mean,
                cash_copy=F(15,8)*n)
if __name__=='__main__':print(json.dumps([run(n) for n in (1,2,4,6)],indent=2,default=str))
