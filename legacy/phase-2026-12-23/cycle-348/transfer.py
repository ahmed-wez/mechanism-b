"""Fit a reference-query order while preserving worst-case validity."""
import sys,json
from itertools import permutations,product
from repair import load,inherited,designer,execute
groups,_,_=load(sys.argv[1])
# One total pseudocount uniformly distributed over the finite rating library.
freq={s:1 for s in product(range(1,6),repeat=3)}
for row in groups[0]:freq[tuple(row[3:])]+=125
packet=tuple(json.loads(json.dumps(list(freq.values()))))
out=[]
for group in groups:
    record={}
    for role in ['H','P','HP']:
        costs=[0,0]
        for r in group:
            b,h,s=inherited(r);contexts=tuple(sorted(set(permutations(b))))
            for j,weights in enumerate([(),packet]):
                tree=designer(b,h,contexts,role,weights)
                cost,_=execute(tree,s)
                costs[j]+=cost
        record[role]=costs
    out.append(record)
print(json.dumps(out,indent=2))
