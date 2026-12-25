"""Pool across nominees while guaranteeing every incumbent job and renew the whole bank."""
from functools import lru_cache
from fractions import Fraction as F
from itertools import product
import json
def moves(a,b,da,db):
    x,y=a-da,b-db
    if min(x,y)<0:return []
    return [(x-u+2*v,y-v+2*u) for u in range(min(2,x)+1) for v in range(min(2-u,y)+1)]
def kernel(a,b):return min(a,b)>=2 and a+b>=6 and all(
    any(min(z)>=2 and sum(z)>=6 for z in moves(a,b,d,2-d)) for d in range(3))
# At total 6 the certified interval is [2,4]. Finish with exactly that stock.
def safe(a,b):return a+b==6 and 2<=a<=4
@lru_cache(None)
def build(t,a,b):
    if t==0:return safe(a,b)
    return all(any(build(t-1,*z) for z in moves(a,b,d,1-d)) for d in range(2))
@lru_cache(None)
def horizon(t,a,b):
    # First site must be served on every possible history through t AND retain its
    # indefinite stand-alone guarantee afterward. Second site's welfare is counted.
    if not t:return F(0) if a+b>=4 and min(a,b)>=1 else None
    accum=F(0)
    for i,j in product(range(2),repeat=2):
        scores=[]
        for accept in (0,1):
            d=i+accept*j
            for z in moves(a,b,d,1+accept-d):
                val=horizon(t-1,*z)
                if val is not None:scores.append(1-accept+val)
        if not scores:return None
        accum+=min(scores)/4
    return accum
def main():
    assert build(2,2,2)
    assert all(kernel(a,6-a) for a in (2,3,4))
    return dict(all_six_unit_states_rechecked=[a for a in range(7) if safe(a,6-a)],
                two_grace_shifts_work=build(2,2,2),minimum_expected_new_site_misses_over_four=str(horizon(4,2,2)))
if __name__=='__main__':print(json.dumps(main(),indent=2))
