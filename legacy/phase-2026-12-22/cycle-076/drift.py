"""Exact resource-risk frontier after potentially silent rewiring."""
from fractions import Fraction as F
from functools import lru_cache
from collections import defaultdict
from demand import WORLD
import json
def frontier(mu):
    prior=(1-mu,mu/2,mu/2)
    b=mu/18;a=F(1,2)+b
    weight=[prior[h]*mult/18 for h,k,bins,mult in WORLD]
    def best(price):
        @lru_cache(None)
        def dp(ids,read):
            total=sum(weight[i] for i in ids)
            small=sum(weight[i] for i in ids if WORLD[i][1]==2)
            v=min(small,total-small)/total
            # A paid observation is optimistically granted a perfect answer.
            v=min(price,v)
            if len(read)<2:
                for j in range(4):
                    if j in read:continue
                    groups=defaultdict(list)
                    for i in ids:groups[WORLD[i][2][j]].append(i)
                    v=min(v,sum(sum(weight[i] for i in g)*dp(tuple(g),read+(j,)) for g in groups.values())/total)
            return v
        return dp(tuple(i for i,p in enumerate(weight) if p),())
    # A true third cell implements the perfect answer on the only unresolved branch.
    for h,k,bins,mult in WORLD:
        if bins[0]==bins[1]==1:assert (bins[2]==1)==(k==2)
    for p in (F(0),b/(2*a),b/a,2*b/a,F(1)):
        assert best(p)==min(b,a*p)
    return dict(drift=mu,no_paid_risk=b,zero_risk_fraction_requiring_payment=a,
                break_even_price_per_unit_loss=b/a)
if __name__=='__main__':print(json.dumps([frontier(x) for x in (F(1,1000),F(1,10),F(2,3))],indent=2,default=str))
