"""Maximum consecutive complete service shifts on a permanently defective independent press."""
from functools import lru_cache
from fractions import Fraction as F
import json
from assay import run_press

@lru_cache(None)
def endurance(a,b,previous,variable):
    best_by_d=[]
    for d in (range(3) if variable else (1,)):
        x,y=a-d,b-(2-d)
        if min(x,y)<0:return 0
        # An idle shift preserves the last direction. A complete service shift counts
        # even when the remaining stock cannot run the press.
        future=endurance(x,y,previous,variable)
        for direction in (0,1):
            outcome=run_press((x,y),previous,direction,{2}) # BA yields one A.
            if outcome is not None:
                (u,v),_=outcome
                future=max(future,endurance(u,v,direction,variable))
        best_by_d.append(1+future)
    return min(best_by_d)
def main():
    rows=[]
    for n in range(2,25):
        fixed=max(endurance(a,n-a,0,False) for a in range(n+1))
        robust=max(endurance(a,n-a,0,True) for a in range(n+1))
        if n%2==0:assert fixed==(n//2)**2==endurance(1,n-1,0,False)
        rows.append(dict(stock=n,balanced=fixed,any_mix=robust))
    return rows
if __name__=='__main__':print(json.dumps(main(),indent=2))
