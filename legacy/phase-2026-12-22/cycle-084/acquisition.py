"""Price optional pre-boundary snapshots, then optimize the post-boundary decision."""
from expiry import MAPS, outcomes, plan, split
from collections import Counter
from functools import lru_cache
from fractions import Fraction as F
import json

@lru_cache(None)
def opening(maps,oldset,price):
    payoff=F(0)
    for flags in range(1,8):
        worlds=Counter()
        for old in oldset: worlds.update(outcomes(maps,old,flags))
        payoff+=plan(worlds)[0]/7
    best=(payoff,None)
    for i in range(3):
        parts=[tuple(o for o in oldset if o>>i&1==bit) for bit in (0,1)]
        if not all(parts):continue
        value=-price+sum(F(len(g),len(oldset))*opening(maps,g,price)[0] for g in parts)
        if value>best[0]: best=(value,i)
    return best
def run():
    result={}
    for price in map(F,['0','1/8','1/4','1/2','1']):
        start=tuple(range(8))
        def entry(m):
            v,op=opening(m,start,price)
            return [str(v),op]
        result[str(price)]={'unknown':entry(MAPS),'learned':entry((MAPS[0],)),
            'partial':{str(a):entry(g) for a,g in split(MAPS,1).items()}}
    return result
if __name__=='__main__':print(json.dumps(run(),indent=2))
