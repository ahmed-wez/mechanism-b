"""Inherited small presses share stocks without using another press's same-shift output."""
from functools import lru_cache
from fractions import Fraction as F
import json
@lru_cache(None)
def successors(n,a,b,d):
    x,y=a-d,b-(n-d)
    if min(x,y)<0:return set()
    result=set()
    for left in range(min(n,y)+1):
        for right in range(min(n-left,x)+1):
            result.add((x-right+2*left,y-left+2*right))
    return result
def exhaustive(n,S):
    safe={(a,b) for a in range(S+1) for b in range(S-a+1)}
    while True:
        new={s for s in safe if all(successors(n,*s,d)&safe for d in range(n+1))}
        if new==safe:return safe
        safe=new
def schedule(n,s,a,d):
    lo=(s-2)//2
    hi=s-lo
    x=a-d;y=s-n-x
    return next(k for k in range(n+1) if k<=y and n-k<=x and lo<=x-n+3*k<=hi)
def run():
    rows=[]
    for n in range(1,13):
        S=(8*n+4)//3
        lo=(S-2)//2
        safe=exhaustive(n,S)
        assert min(sum(s) for s in safe)==S
        transcript={}
        for a in range(lo,S-lo+1):
            for d in range(n+1):
                k=schedule(n,S,a,d)
                assert (a-d-n+3*k,S-(a-d-n+3*k)) in safe
                transcript[str((a,d))]=k
        rows.append(dict(children=n,pooled=S,independent=4*n,stock_saved=4*n-S,
                         compiled=transcript if n==2 else None))
    return rows
if __name__=='__main__':print(json.dumps(run(),indent=2))
