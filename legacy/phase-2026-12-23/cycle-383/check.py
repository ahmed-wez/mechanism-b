"""Check renewal values using truncated-horizon full returns, ignoring policy iteration."""
from itertools import product, permutations
from fractions import Fraction
from pathlib import Path
import json,numpy as np
maps=list(permutations(range(3)))
qs=np.array([[perm[s]==k for perm in maps] for s,k in product(range(3),repeat=2)])
masks=sorted(range(1,64),key=int.bit_count)
parts={};correct={}
for g in masks:
    subset=[i for i in range(6) if g>>i&1]
    ps=qs[:,subset].mean(1)
    correct[g]=3*np.maximum(ps,1-ps)
    parts[g]=set()
    for q in qs:
        l=sum(1<<i for i in subset if q[i])
        if l and l!=g:parts[g].add((l,g^l))
for param,rows in json.loads(Path(__file__).with_name('renewal.json').read_text()).items():
    p=float(Fraction(param));before=np.zeros(64);dead=0
    for _ in range(125):
        current=np.zeros((64,9))
        for g in masks:
            row=correct[g]+max(1+p*dead,p*before[g])
            for l,r in parts[g]:
                test=(l.bit_count()*current[l]+r.bit_count()*current[r])/g.bit_count()-.25
                row=np.maximum(row,test)
            current[g]=row
        before=current.mean(1);dead=2+p*dead
    for size,g in [(6,63),(2,3),(1,1)]:
        assert abs(before[g]-dead-float(Fraction(rows[str(size)]['relative_value'])))<1e-10
print('Verified 15 renewal values by an independent 125-round full-return recursion.')
