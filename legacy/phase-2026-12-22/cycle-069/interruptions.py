"""Minimum cumulative missed jobs, allowing continued production during interruptions."""
from functools import lru_cache
from itertools import product
from assay import run_press
import json

@lru_cache(None)
def minimum(t,a,b,prev,damaged=True):
    if not t:return 0
    # Extra stock beyond all remaining uses of that type, seeds included, has no value.
    if max(a,b)>2*t:return minimum(t,min(a,2*t),min(b,2*t),prev,damaged)
    best=2*t
    for u,v in product(range(min(1,a)+1),range(min(1,b)+1)):
        x,y=a-u,b-v
        cost=2-u-v
        if cost>=best:continue
        # Idle cannot improve on every feasible productive operation by dominance,
        # but remains a feasible choice (including when both stocks are zero).
        best=min(best,cost+minimum(t-1,x,y,prev,damaged))
        for direction in (0,1):
            outcome=run_press((x,y),prev,direction,{2} if damaged else set())
            if outcome:
                (nx,ny),_=outcome
                best=min(best,cost+minimum(t-1,nx,ny,direction,damaged))
                if best==0:return 0
    return best
def main():
    return [dict(shifts=t,damaged=minimum(t,1,1,0),healthy=minimum(t,1,1,0,False))
            for t in (1,2,4,8,12,16,24)]
if __name__=='__main__':print(json.dumps(main(),indent=2))
