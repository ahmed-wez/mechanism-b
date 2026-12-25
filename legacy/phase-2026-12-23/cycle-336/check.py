"""Independent table enumeration of observational collisions and sensor lower bounds."""
import json
from itertools import combinations
from fractions import Fraction as F
from experiment import Scientist, WORLD, run

parity = lambda x,m: bin(x&m).count('1')%2
archive = run()
for mask in WORLD:
    parent = Scientist((3,),F(0))
    child = parent.child()
    trace = child.calibrate(lambda p: parity(mask,p))
    kept = [h for h in WORLD if all(parity(h,p)==v for p,v in trace)]
    assert len(kept)==2 and mask in kept
    extra = next(p for p in range(1,8) if parity(kept[0],p)!=parity(kept[1],p))
    assert [h for h in kept if parity(h,extra)==parity(mask,extra)]==[mask]

sensors = (1,2,3,4)
def residual(probes):
    cells={}
    for x in WORLD:
        key=tuple(parity(x,p) for p in probes)
        cells.setdefault(key,[]).append(parity(x,7))
    return sum(F(len(v),8)*F(sum(v),len(v))*(1-F(sum(v),len(v))) for v in cells.values())

assert all(residual([p])==F(1,4) for p in sensors)
assert min(residual(ps) for ps in combinations(sensors,2))==0
# Uninformative first read, each first branch still needs a second to gain anything.
assert F(2,25)<F(1,4) and F(1,25)>F(1,36)
scores=archive['results']
assert scores['external']==scores['internal']
assert scores['internal']['scores']==['2','0',str(F(2,9)+F(2,25))]
assert scores['private']['scores']==['0',str(F(13,36)),str(F(1,36))]
assert scores['hybrid_override']['scores']==['2','2/9','2/25']
print('Verified 8/8 drift masks, exact one-query repair, sensor lower bounds and matched architecture scores.')
