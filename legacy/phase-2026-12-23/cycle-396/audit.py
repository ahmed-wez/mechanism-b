"""Exact enumeration on balanced finite populations. Units are records or errors."""
import json
from itertools import product

def risk(missing0,missing1):
    # If labeled, use its truthful bit. Choose one action on silence.
    return min(sum((missing0,missing1)[s] for s in (0,1) if action!=s)
               for action in (0,1))

def check(n):
    for released in range(2*n+1):
        results=[]
        for r0 in range(n+1):
            r1=released-r0
            if 0<=r1<=n:results.append(risk(n-r0,n-r1))
        missing=2*n-released
        assert (min(results),max(results))==(max(0,n-released),missing//2)

def menu(n,release_counts):
    # All pairs sharing a state population are jointly feasible: choose arbitrary
    # donor subsets per state in each arm. No monotonicity across arms assumed.
    policies=[]
    for total in release_counts:
        policies.append([(r,total-r) for r in range(n+1) if 0<=total-r<=n])
    return [(risk(n-p[0],n-p[1])-risk(n-h[0],n-h[1]),h,p)
            for h,p in product(*policies)]
for n in range(1,101):
    check(n)
scores=menu(50,[60,50])
print(json.dumps(dict(population=100,returned=[60,50],
                      min_gain=min(scores),max_gain=max(scores),
                      feasible_pairs=len(scores),verified_populations=100),indent=2))
