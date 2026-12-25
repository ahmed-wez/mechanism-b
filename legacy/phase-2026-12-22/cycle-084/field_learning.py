"""A feasible service-and-learn competitor. Quotes are evaluated under the true map."""
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
from expiry import MAPS,field,outcomes,plan,read,maskjobs

@lru_cache(None)
def transition(maps,true):
    mass=defaultdict(F); profit=F(0)
    for old,flags in product(range(8),range(1,8)):
        general=outcomes(maps,old,flags)
        _,_,op,_=plan(general)
        # On a single-port event interrogate an unresolved possible target.
        if flags.bit_count()==1:
            j=flags.bit_length()-1; candidates=sorted({m[j] for m in maps})
            if len(candidates)>1:
                op=candidates[old%len(candidates)]
        actual=outcomes((true,),old,flags)
        for s,num in actual.items():
            signal=None if op is None else read(s,op)
            def compatible(v):
                return op is None or read(v,op)==signal
            group=tuple(m for m in maps if any(compatible(v) for v in outcomes((m,),old,flags)))
            safe=maskjobs([v for v in general if compatible(v)])
            assert true in group and safe & ~maskjobs([s])==0
            p=F(num,56*sum(actual.values()))
            profit+=p*(4*safe.bit_count()-int(op is not None))
            mass[group]+=p
    assert sum(mass.values())==1
    return profit,mass
@lru_cache(None)
def until(maps,true):
    if len(maps)==1:return F(0),F(0)
    cash,mass=transition(maps,true)
    gap=field((true,))[0]-cash; duration=F(1)
    for g,p in mass.items():
        if g!=maps:
            v,t=until(g,true)
            gap+=p*v; duration+=p*t
    leave=1-mass[maps]
    return gap/leave,duration/leave
def analysis():
    rows=[until(MAPS,m) for m in MAPS]
    return dict(by_map=[[str(v) for v in row] for row in rows],
                average=[str(sum(col)/len(rows)) for col in zip(*rows)])
if __name__=='__main__':print(json.dumps(analysis(),indent=2))
