"""Choose paid bench trials, then compile a decoder for fresh independent dispatches."""
from fractions import Fraction as F
from itertools import permutations
from functools import lru_cache
import json
maps=list(permutations(range(4)))
cost=F(1,8)
@lru_cache(None)
def instrument(history):
    valid=[m for m in maps if all(m[h]==c for h,c in history)]
    wi=F(1,4**len(history))
    norm=wi+F(len(valid),24)
    def law(h):
        return [(wi/4+F(sum(m[h]==c for m in valid),24))/norm for c in range(4)]
    cash=harm=F(0)
    decoder={}
    for h in range(4):
        for j in (0,1):
            one=sum(p for c,p in enumerate(law(h)) if c&(1<<j))
            p=max(one,1-one)
            guess=int(one>F(1,2)) if p>F(5,8) else None
            decoder[(h,j)]=guess
            if guess is not None:
                cash+=(2*p-F(5,4))/8
                harm+=p/8
    return cash,harm,decoder,tuple(tuple(law(h)) for h in range(4))

@lru_cache(None)
def solve(history,left):
    cash,harm,_,laws=instrument(history)
    # Four deployments; no feedback until the batch closes.
    best=(4*cash,4*harm,F(0),'stop')
    if left:
        for h in range(4):
            val=-cost;hits=count=F(0)
            for c,p in enumerate(laws[h]):
                if not p:continue
                child=solve(tuple(sorted(history+((h,c),))),left-1)
                val+=p*child[0];hits+=p*child[1];count+=p*child[2]
            if val>best[0]:
                best=(val,hits,1+count,h)
    return best
def main():
    rows=[]
    for d in range(4):
        cash,harm,n,act=solve((),d)
        rows.append(dict(max_trials=d,increment=str(cash),displacements=str(harm),trials=str(n),first=act))
    branches={str(c):solve(((0,c),),2)[3] for c in range(4)}
    return dict(results=rows,second_action=branches)
if __name__=='__main__':print(json.dumps(main(),indent=2))
