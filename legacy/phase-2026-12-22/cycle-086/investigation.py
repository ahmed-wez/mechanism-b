"""Replay qualification using inert parcels, endpoint pickups and independently witnessed test racks."""
import json
from itertools import combinations, combinations_with_replacement, product
from fractions import Fraction as F

def count(load,mask): return sum((mask>>i)&1 for i in load)
def observe(load,sensor):
    mask,limit=sensor
    return min(count(load,mask),limit)
def reading(load,meters): return tuple(observe(load,s) for s in meters)
def loads(n): return tuple(combinations_with_replacement(range(4),n))
def differences(family,meters):
    return [(x,y) for x,y in combinations(family,2) if reading(x,meters)==reading(y,meters)]
def choose_meter(pairs,candidates):
    for n in range(len(candidates)+1):
        for row in combinations(candidates,n):
            if all(reading(x,row)!=reading(y,row) for x,y in pairs):return row
    return None
def learn_channel(field,maximum,prior=None):
    # Any nonempty tap group and integer saturation up to the approved load size.
    hypotheses=[(mask,cap) for mask in range(1,16) for cap in range(1,maximum+1)]
    tests=[x for n in range(1,maximum+1) for x in loads(n)]
    trace=[]
    for x,y in prior or ():
        hypotheses=[h for h in hypotheses if observe(x,h)==y]
    while any(len({observe(x,h) for h in hypotheses})>1 for x in tests):
        def score(x):
            counts=[sum(observe(x,h)==r for h in hypotheses) for r in range(maximum+1)]
            return max(counts),sum(c*c for c in counts),len(x),x
        x=min(tests,key=score); y=observe(x,field); trace.append([x,y])
        hypotheses=[h for h in hypotheses if observe(x,h)==y]
    assert hypotheses and all(observe(x,hypotheses[0])==observe(x,field) for x in tests)
    return hypotheses[0],trace
OLD=((10,2),(12,2))
def batch(n,base,newcap):
    family=loads(n); pairs=differences(family,base)
    candidates=tuple((m,newcap) for m in range(1,16))
    add=choose_meter(pairs,candidates)
    per_request=[len(choose_meter([(x,y) for y in family if y!=x],candidates)) for x in family]
    return dict(old_collisions=len(pairs),example=pairs[:1],install=add,
                complete=len(differences(family,base+add))==0 if add is not None else False,
                adjustable_max=max(per_request),adjustable_mean=str(F(sum(per_request),len(family))))
def run():
    fixtures=[learn_channel(s,2) for s in OLD]
    recovered=tuple(f[0] for f in fixtures)
    g1=batch(2,recovered,2)
    # Commission ordered taps by testing their installed responses as well.
    fixtures.extend(learn_channel(s,2) for s in g1['install'])
    inherited=tuple(f[0] for f in fixtures)
    evidence=[trace for _,trace in fixtures]
    # Actual next generation retains these physical gauges; cap 2 was the previous qualification limit.
    next_studies=[learn_channel(s,3,prior=t) for s,t in zip(inherited,evidence)]
    reset=[learn_channel(s,3) for s in inherited]
    again=tuple(h for h,_ in next_studies)
    g2=batch(3,again,3)
    g2_new=[learn_channel(s,3) for s in g2['install']]
    return dict(first=g1,second=g2,first_calibration=evidence,second_calibration=[t for _,t in next_studies],
                second_reset_tests=sum(len(t) for _,t in reset),new_calibration=[t for _,t in g2_new],
                final=again+tuple(s for s,_ in g2_new))
if __name__=='__main__':print(json.dumps(run(),indent=2))
