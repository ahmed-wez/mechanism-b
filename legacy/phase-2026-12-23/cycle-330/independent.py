"""Decision-tree search over *all* additional pairwise readings on a broken cycle."""
from functools import lru_cache
from itertools import combinations
from math import ceil,log2
import json

def audit(n):
    # All observed oriented edge readings 0 except closing edge +1.
    # Hypothesis j attributes the sole bad reading to oriented edge j.
    values=[]
    for j in range(n):
        edge=[0]*(n-1)+[1]
        edge[j]-=1
        u=[0]
        for d in edge[:-1]:u.append(u[-1]+d)
        values.append(u)
    queries=[]
    for a,b in combinations(range(n),2):
        answers=[v[b]-v[a] for v in values]
        assert len(set(answers))==2
        queries.append(sum(1<<j for j,k in enumerate(answers) if k==min(answers)))
    @lru_cache(None)
    def depth(mask):
        if mask.bit_count()==1:return 0
        return 1+min(max(depth(mask&q),depth(mask&~q)) for q in queries if mask&q and mask&~q)
    value=depth((1<<n)-1)
    assert value==ceil(log2(n))
    return value
print(json.dumps({n:audit(n) for n in range(3,11)}))
