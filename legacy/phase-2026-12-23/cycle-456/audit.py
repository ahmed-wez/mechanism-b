"""Integer Gram determinants and an independent exact endpoint inversion."""
from itertools import combinations,permutations
from pathlib import Path
from fractions import Fraction as F
import json,numpy as np
I=np.eye(6,dtype=int);h=I[-1]
ops=list(I)+[I[i]+s*I[j] for i,j in combinations(range(6),2) for s in (-1,1)]
def det(A):
    total=0
    for p in permutations(range(len(A))):
        sign=(-1)**sum(p[i]>p[j] for i,j in combinations(range(len(A)),2))
        term=sign
        for i,j in enumerate(p):term*=int(A[i,j])
        total+=term
    return total
count=valid=0
for rows in combinations(ops,3):
    V=np.array(rows)
    if det(V@V.T)==0:continue
    count+=1;W=np.vstack((V,h));valid+=det(W@W.T)==0
assert (count,valid)==(7000,1220)
# With either selected coordinate and a fixed shift scaled in the a direction,
# the endpoint update divided by the common scale is -c/(6+c).
for c in (F(0),F(7,4),F(4)):
    q=-c/(6+c);assert -6*q/(1+q)==c
print('exact full-rank/target-observable triples',count,valid,'; rational metric inversion passed')
rows=json.loads((Path(__file__).parent/'results.json').read_text())
for r in rows:
    if r['method'] in ('target_observable','indirect'):
        assert r['ambiguous_routes']==0 and all(m['direct'][0]==0 for m in r['metric'])
    if r['method']=='published':assert abs(r['known_family_alpha']-.8)<1e-10
