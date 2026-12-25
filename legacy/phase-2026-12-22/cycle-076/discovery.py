"""Calibrate a complementary pair by perturbing selected bins on a reversible reference stand."""
from fractions import Fraction as F
from itertools import combinations,product
from functools import lru_cache
import json
def pairings(items):
    if not items:
        yield ();return
    a,*rest=items
    for b in rest:
        for tail in pairings(tuple(i for i in rest if i!=b)):yield ((a,b),)+tail
def observe(wiring,drives,port):
    # Initially all reference bins contain 10. Each active actuator transfers one
    # unit from its complementary bin into itself. Restoration is the inverse move.
    load=[10]*(2*len(wiring));old=load.copy()
    for a,b in wiring:
        change=(a in drives)-(b in drives)
        load[a]+=change;load[b]-=change
    response=load[port]-old[port]
    for a,b in wiring:
        change=(a in drives)-(b in drives)
        load[a]-=change;load[b]+=change
    assert load==old
    return response
def acquire(wiring):
    candidates=list(range(1,2*len(wiring)));history=[]
    while len(candidates)>1:
        group=candidates[:len(candidates)//2]
        outcome=observe(wiring,group,0)
        history.append(dict(driven=group,observation=outcome))
        candidates=group if outcome==-1 else [i for i in candidates if i not in group]
    return (0,candidates[0]),history
def run():
    out=[]
    for n in (4,6,8):
        all_h=list(pairings(tuple(range(n))));tests=0;worst=0;replays=0
        for h in all_h:
            pair,history=acquire(h);assert pair in h
            tests+=len(history);worst=max(worst,len(history))
            # Transfer to a fresh two-lot balance decision. Independent scorer sees all bins.
            for k,l in product((3,5,8),repeat=2):
                def bins(total,shift):
                    v=[0]*n
                    for j,(a,b) in enumerate(h):
                        v[a]=(j+shift)% (total+1);v[b]=total-v[a]
                    return v
                a,b=bins(k,1),bins(l,2)
                predicted=n//2*(a[pair[0]]+a[pair[1]]-b[pair[0]]-b[pair[1]])
                assert predicted==sum(a)-sum(b)
                replays+=1
        assert worst==(n-2).bit_length()
        out.append(dict(bins=n,possible_wirings=len(all_h),mean_tests=str(F(tests,len(all_h))),
                        worst_tests=worst,balance_cases=replays))
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2))
