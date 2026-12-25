"""Compute the best advantage per opening read via finite-policy fractional optimization."""
from itertools import product
from fractions import Fraction as F
from functools import lru_cache
import json
from acquisition import opening
from expiry import MAPS
def critical(maps):
    all_old=tuple(range(8))
    def branches(olds,i):
        return [tuple(o for o in olds if o>>i&1==v) for v in (0,1)]
    p=F(0)
    while True:
        @lru_cache(None)
        def count(olds):
            _,q=opening(maps,olds,p)
            if q is None:return F(0)
            return 1+sum(count(g)/2 for g in branches(olds,q))
        options=[]
        for i in range(3):
            parts=branches(all_old,i)
            net=-p+sum(opening(maps,g,p)[0]/2 for g in parts)
            cost=1+sum(count(g)/2 for g in parts)
            options.append((net,cost))
        net,cost=max(options)
        if net==1:return str(p)
        assert net>1
        p+=(net-1)/cost
print(json.dumps({'unlearned':critical(MAPS),'learned':critical((MAPS[0],))},indent=2))
