"""Derive the finite gross gain independently from the latent physical trials."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json

here=Path(__file__).resolve().parent
res=json.loads((here/'handoff.json').read_text())
counts=Counter()
for ds,us,vs in product(product(range(2),repeat=2),repeat=3):
    w=1
    for d,u,v in zip(ds,us,vs):
        w*=(7 if d==u else 1)*(3 if d==v else 1)
    flips=sum(u!=v for u,v in zip(us,vs))
    label=sum(us)%2
    counts[flips,label]+=w
    counts[flips,'diff']=counts.get((flips,'diff'),0)+w*((7 if label==sum(ds)%2 else -7)+(1 if label==sum(vs)%2 else -1))
weights=[F(counts[k,0]+counts[k,1],4096) for k in range(3)]
cost=[F(counts[k,'diff'],8*(counts[k,0]+counts[k,1])) for k in range(3)]
loss=F(0)
for group in product(range(3),repeat=6):
    probability=F(1)
    for kind in group:probability*=weights[kind]
    loss+=F(3,4)*probability*min(cost[kind] for kind in group)
gain=F(0)
for group in product(range(3),repeat=5):
    p=F(1)
    for kind in group:p*=weights[kind]
    gain+=F(2,8)*p*max(0,2*group.count(1)-5)
assert gain-loss==F(res['net']) and gain>loss
print('Independent exact net gain',gain-loss)
