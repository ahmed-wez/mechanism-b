"""Exact Bayes-optimal acquisition in unnormalized likelihood units."""
from fractions import Fraction as F
from functools import cache
from math import comb
import json
def net(n,penalty,cost):
    @cache
    def visit(a,b):
        # Joint masses times 2*3**(a+b); emissions are Bernoulli(2/3) vs Bernoulli(1/3).
        s,h=2**a,2**b
        v=max(0,s-penalty*h)
        if a+b<n:
            buy=(visit(a+1,b)+visit(a,b+1))/3-cost*(s+h)
            v=max(v,buy)
        return v
    return F(visit(0,0),2)
def inherited(n,penalty):
    good=bad=0
    for a in range(n+1):
        if 2**a>penalty*2**(n-a):
            good+=comb(n,a)*2**a
            bad+=comb(n,a)*2**(n-a)
    return F(good,2*3**n),F(bad,2*3**n)
rows={}
for lam in (1,2,4,8,16,64):
    rows[lam]={}
    for n in (1,3,5,7,12):
        good,bad=inherited(n,lam)
        free=net(n,F(lam),F(0))
        assert free==good-lam*bad
        rows[lam][n]=dict(paid=str(net(n,F(lam),F(1,4))),marginal=str(free),
                          good=str(good),harm=str(bad))
print(json.dumps(rows,indent=2))
