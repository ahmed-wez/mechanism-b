"""Exact experiment planning with a pathwise budget for productive overrun."""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
import json
root=Path(__file__).resolve().parent

def plan(maximum,budget):
    # Remaining capacities are an interval. Prior work already imposed at its
    # lower endpoint is 'spent'; each prior overload reduces that work by one
    # for each step upward in possible capacity.
    infinity=maximum+1
    @lru_cache(None)
    def solve(lo,hi,spent,failures):
        if lo==hi:return 0,None
        best=(infinity,None)
        for x in range(lo+1,min(hi,lo+budget-spent)+1):
            bad,_=solve(lo,x-1,spent+x-lo,failures+1)
            if bad>=best[0]-1:continue
            good,_=solve(x,hi,spent-failures*(x-lo),failures)
            depth=1+max(bad,good)
            if depth<best[0]:best=(depth,x)
        return best
    depth,_=solve(0,maximum,0,0)
    assert depth<=maximum
    records=[]
    for truth in range(maximum+1):
        lo,hi,spent,failures=0,maximum,0,0
        harm=lost=0;tests=[]
        while lo<hi:
            _,x=solve(lo,hi,spent,failures)
            tests.append(x)
            harm+=max(0,x-truth);lost+=max(0,truth-x)
            if x>truth:
                hi=x-1;spent+=x-lo;failures+=1
            else:
                spent-=failures*(x-lo);lo=x
        assert lo==truth and harm<=budget
        records.append((len(tests),harm,lost,tests))
    assert max(r[0] for r in records)==depth
    return dict(depth=depth,max_harm=max(r[1] for r in records),
                high_capacity_lost=records[-1][2],high_capacity_tests=records[-1][3])

def grid():
    return {m:{h:plan(m,h) for h in (1,2,3,4,7,12,m)} for m in (15,31)}

if __name__=='__main__':
    rows=grid()
    (root/'scale.json').write_text(json.dumps(rows,indent=2)+'\n')
    print(rows[31])
