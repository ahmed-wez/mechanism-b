"""Which certificate suffices after every permitted future relabeling?"""
from functools import lru_cache
from itertools import permutations,combinations,product
from math import comb,perm,factorial
from fractions import Fraction as F
import json
from synthesis import H,probe,MOUNTS
from discovery import pairings
def mate(h,i):return next(b if a==i else a for a,b in h if i in (a,b))
def restriction(h,orbit):return tuple(mate(h,i) for i in orbit)
def count(n,k):
    total=0
    for j in range(max(0,k-n//2),k//2+1):
        total+=comb(k,2*j)*factorial(2*j)//(2**j*factorial(j))*perm(n-k,k-2*j)
    return total
def transport(h,mount):
    inv={v:j for j,v in enumerate(mount)}
    return tuple(sorted(tuple(sorted((inv[a],inv[b]))) for a,b in h))
def best_tree(n):
    hs=tuple(pairings(tuple(range(n))));full=(1<<len(hs))-1;tests=set()
    for i in range(n):
        others=[j for j in range(n) if j!=i]
        for k in range(1,n//2):
            for subset in combinations(others,k):
                yes=sum((mate(h,i) in subset)<<v for v,h in enumerate(hs))
                tests.add(min(yes,full^yes))
    rows=[]
    for k in range(1,n+1):
        types={}
        for i,h in enumerate(hs):
            tag=restriction(h,range(k));types[tag]=types.get(tag,0)|(1<<i)
        @lru_cache(None)
        def dp(mask):
            if any(mask&t==mask for t in types.values()):return 0,0
            choices=set()
            for t in tests:
                a=mask&t;b=mask^a
                if a and b:choices.add(min(a,b))
            total=mask.bit_count()
            # Sum leaf depths over equiprobable original wirings. Secondary: worst depth.
            return min((total+x[0]+y[0],1+max(x[1],y[1]))
                       for a in choices for x,y in [(dp(a),dp(mask^a))])
        score,worst=dp(full)
        rows.append(dict(orbit=k,states=len(types),mean=F(score,len(hs)),worst_among_mean_optimal=worst))
    return rows
def run():
    groups=[]
    good=[s for s in MOUNTS if probe(s,1,2)]
    for a,b in product(good,repeat=2):
        compose=tuple(a[i] for i in b)
        assert compose in good
    opened=0
    for s,t in product(MOUNTS,repeat=2):
        current=transport(transport(H[1],s),t)
        composite=tuple(s[i] for i in t)
        assert current==transport(H[1],composite)
        assert probe(composite,1,mate(current,0))
        opened+=1
    for n in (4,6,8,10):
        hs=list(pairings(tuple(range(n))))
        observations=[len({restriction(h,range(k)) for h in hs}) for k in range(1,n+1)]
        assert observations==[count(n,k) for k in range(1,n+1)]
        groups.append(dict(bins=n,counts=observations))
    h1=((0,1),(2,3),(4,5));h2=((0,1),(2,4),(3,5))
    mount=(2,1,0,3,4,5)
    assert mate(h1,0)==mate(h2,0)
    return dict(unchanged_compositions=len(good)**2,repaired_compositions=opened,orbit_counts=groups,
                optimal_six_bin_acquisition=best_tree(6),
                witness_new_partners=[mate(transport(h,mount),0) for h in (h1,h2)])
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
