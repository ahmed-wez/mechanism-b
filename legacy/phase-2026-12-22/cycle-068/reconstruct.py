"""Recover shared-use multiplicities from aggregate two-grade live-site experiments."""
from itertools import combinations,combinations_with_replacement,product
from collections import Counter
from interface import failures
import json

def infer(n,read):
    recovered={}
    for i in range(n):
        others=set(range(n))-{i}
        def split(B):
            return read(tuple(1 if j==i else 2 if j in B else 3 for j in range(n)))
        total=split(others)
        exact={}
        for k in range(1,n):
            for part in combinations(sorted(others),k):
                s=frozenset(part)
                contained=total-split(others-s)
                exact[s]=contained-sum(v for t,v in exact.items() if t<s)
                key=tuple(sorted(s|{i}))
                if key in recovered:assert recovered[key]==exact[s]
                recovered[key]=exact[s]
    return {k:v for k,v in recovered.items() if v}
def main():
    edges=[s for k in (1,2,3) for s in combinations(range(3),k)]
    worlds=checks=0
    for orders in combinations_with_replacement(edges,3):
        readings={}
        def read(o):
            if o not in readings:readings[o]=failures(o,orders)
            return readings[o]
        counts=infer(3,read)
        assert counts=={e:n for e,n in Counter(orders).items() if len(e)>1}
        inferred=[s for s,n in counts.items() for _ in range(n)]
        for o in product(range(1,8),repeat=3):
            assert failures(o,inferred)==failures(o,orders)
            checks+=1
        worlds+=1
    return dict(worlds=worlds,prospective_configurations=343,checked=checks,
                distinct_physical_probes_in_full_algorithm=len(readings))
if __name__=='__main__':print(json.dumps(main(),indent=2))
