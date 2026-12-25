"""Independent future-behavior signatures, using physical coordinates and no fitted model."""
from itertools import product
from collections import Counter
from pathlib import Path
import json
states=list(product(range(4),repeat=3))
def step(s,k):
    a,b,v=s
    return [(b,a,v),((a+1)%4,b,v),(a,b,(v+1)%4)][k]
def trace(s,w):
    for k in w:s=step(s,k)
    return s
words=[w for n in range(5) for w in product(range(3),repeat=n)]
def signature(s,w):
    a,b,v=trace(s,w)
    return a>=2,(a>=2 and v!=0)
sigs=[[signature(s,w) for w in words] for s in states]
sizes=[len({tuple(row[i] for row in sig) for sig in sigs}) for i in (0,1)]
assert sizes==[16,64]
for oldphase in [0,1]:
    bad=sum(a>=2 and v==oldphase for a,b,v in states)*81
    assert bad==648
print('minimum prediction states from distinct reachable action signatures',sizes)
print('full-domain objective conflicts per 5184 decisions',bad)
