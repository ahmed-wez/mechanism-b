"""Exact optimal assay count for identification, with a constructive upper bound and entropy pruning."""
from functools import lru_cache
from calibration import LAWS,PROBES,observed
import json

def optimum(channel):
    partitions=set()
    for p in PROBES:
        blocks={}
        for i,g in enumerate(LAWS):
            k=observed(g,p,channel);blocks[k]=blocks.get(k,0)|(1<<i)
        partitions.add(tuple(sorted(blocks.values())))
    alphabet=max(map(len,partitions))
    @lru_cache(None)
    def lower(n):
        # Minimum external path length for an unconstrained tree with at most alphabet children.
        queue=[1]*n
        if n<2:return 0
        pad=(alphabet-1-(n-1)%(alphabet-1))%(alphabet-1)
        queue=sorted(queue+[0]*pad);cost=0
        while len(queue)>1:
            weight=sum(queue[:alphabet]);cost+=weight
            queue=sorted(queue[alphabet:]+[weight])
        return cost
    @lru_cache(None)
    def solve(mask):
        n=mask.bit_count()
        if n<=1:return 0
        options={tuple(sorted(v for b in part if (v:=b&mask))) for part in partitions}
        options.discard((mask,))
        best=n*(n+1)//2-1  # repeatedly separate at least one case; valid for distinguishable profiles
        for chunks in sorted(options,key=lambda v:sum(k.bit_count()**2 for k in v)):
            bound=n+sum(lower(v.bit_count()) for v in chunks)
            if bound>=best:continue
            best=min(best,n+sum(solve(v) for v in chunks))
            if best==lower(n):break
        return best
    return dict(total_assays=solve((1<<len(LAWS))-1),evaluated_subsets=solve.cache_info().misses,
                different_partitions=len(partitions))
if __name__=='__main__':print(json.dumps({c:optimum(c) for c in ('cash','both')},indent=2))
