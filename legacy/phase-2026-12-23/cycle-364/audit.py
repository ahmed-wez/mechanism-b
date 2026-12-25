"""Independent exact backward induction for all possible three-signal mandates."""
from fractions import Fraction as F
from itertools import product
from functools import cache
from collections import Counter
import json
worlds=list(product(range(2),repeat=3))
def optimize(labels,broken):
    @cache
    def solve(ids,unused):
        # numerator in eighths of a payoff unit, summed over compatible worlds.
        n=len(ids);c=sum(labels[i] for i in ids)
        options=[(0,0,0)]
        for right in (n-c,c):
            for amount in (8,12):
                gross=amount*(2*right-n)
                options.append((gross,gross,gross))
        if len(unused)>1:
            for j in unused:
                left=tuple(i for i in ids if worlds[i][j]==0)
                right=tuple(i for i in ids if worlds[i][j]==1)
                rem=tuple(x for x in unused if x!=j)
                u,low,hi=solve(left,rem);v,l,h=solve(right,rem)
                gift=7*n if broken and len(unused)==3 and j in (0,1) else 0
                options.append((u+v-n+gift,low+l-n,hi+h-n))
        top=max(t[0] for t in options)
        return top,min(v for sc,v,h in options if sc==top),max(h for sc,v,h in options if sc==top)
    return tuple(F(x,64) for x in solve(tuple(range(8)),(0,1,2)))
results=Counter();cases=Counter()
for t in product(range(2),repeat=8):
    v,_,_=optimize(t,False);b,lo,hi=optimize(t,True)
    assert lo<=hi<=v
    results[str(v-hi)]+=1
    cases[str(v-lo)]+=1
official=tuple(1-w[2] for w in worlds)
assert optimize(official,False)==(F(11,8),)*3
assert optimize(official,True)==(F(17,8),F(5,4),F(5,4))
print(json.dumps(dict(regret_best_tie=results,regret_worst_tie=cases),indent=2))
