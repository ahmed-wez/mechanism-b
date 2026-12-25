"""One successor recipient, potentially stale inherited instrument codebook."""
from itertools import permutations,combinations
from fractions import Fraction as F
from functools import lru_cache
import json

maps=tuple(permutations(range(4)))
def prior(regime):
    if regime=='reset':return tuple((m,F(1,24)) for m in maps)
    base=maps[0]
    return tuple((m,F(3,4) if m==base else F(1,24)) for m in maps
                 if m==base or sum(a!=b for a,b in zip(m,base))==2)
@lru_cache(None)
def dispatch(states,tag,gain,price,fee):
    # Observed instrument code is tag. A numbered standard reveals the code it produces.
    def condition(branch):return tuple((m,p/sum(z for _,z in branch)) for m,p in branch)
    options=[(F(0),F(0),F(0),'decline')]
    for t in range(4):
        match=sum(p for m,p in states if m[t]==tag)
        options.append((gain*match-price,match,F(0),'plug '+str(t)))
        groups={}
        for m,p in states:groups.setdefault(m[t],[]).append((m,p))
        if len(groups)<2:continue
        children=[(sum(p for m,p in b),dispatch(condition(b),tag,gain,price,fee)) for b in groups.values()]
        options.append((sum(p*x[0] for p,x in children)-fee,sum(p*x[1] for p,x in children),
                        1+sum(p*x[2] for p,x in children),'standard '+str(t)))
    return max(options,key=lambda x:(x[0],x[1],-x[2]))
def run():
    rows=[]
    for regime in ('reset','inherited'):
        for gain in (2,6):
            for fee in (F(1,8),F(1)):
                p=F(35,16)
                out=dispatch(prior(regime),0,gain,p,fee)
                rows.append(dict(mode=regime,gain=gain,strike=p,test_fee=fee,net=out[0],
                                 physical_fit=out[1],tests=out[2],first=out[3]))
    return rows
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
