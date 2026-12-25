"""Compute robust bootstrapping policies while a parent remains in full service."""
from functools import lru_cache
from itertools import product
import json
def viable(a,b):
    return a>=1 and b>=1 and a+b>=4
kits=[(a,4-a) for a in (1,2,3)]
def ends(a,b,dividend,kind):
    return any(a>=x+u+dividend*int(kind=='A')
               and b>=y+v+dividend*int(kind=='B') and a+b>=8+dividend
               for x,y in kits for u,v in kits)
def solve(t,a,b,dividend,kind,known):
    @lru_cache(None)
    def win(t,a,b):
        if not t:return ends(a,b,dividend,kind)
        for d in known:
            x,y=a-d,b-1+d
            if min(x,y)<0:return False
            # All seeds in a shift must already be present, including the child's.
            if not any(win(t-1,x-u+2*v,y-v+2*u)
                       for u in range(min(x,2)+1) for v in range(min(y,2-u)+1)):return False
        return True
    return win(t,a,b)
def main():
    rows=[]
    for s in kits:
        for kind in ('either','A','B'):
            for q in (0,1,2,3,4):
                t=next(t for t in range(4+q,12+q) if solve(t,*s,q,kind,(0,1)))
                rows.append(dict(start=s,dividend=q,kind=kind,shifts=t))
    return rows
if __name__=='__main__':print(json.dumps(main(),indent=2))
