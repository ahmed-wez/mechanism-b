"""Verify the price in design freedom of a fixed, indefinitely reusable admission rule."""
from itertools import permutations,product
from math import factorial
import json
def run():
    rows=[]
    for n in (4,6,8,10):
        m=n//2
        sizes=[2**k*factorial(k)*factorial(n-2*k) for k in range(1,m+1)]
        assert max(sizes)==max(sizes[0],sizes[-1])
        rows.append(dict(bins=n,one_step=factorial(n)//(n-1),closed_max=max(sizes),
                         by_edge_orbit=sizes))
    n=6
    edge=lambda s:s[0]//2==s[1]//2
    perms=list(permutations(range(n)));allowed=[s for s in perms if edge(s)]
    count=0;witness=None
    for a,b in product(allowed,repeat=2):
        c=tuple(a[i] for i in b)
        if not edge(c):
            count+=1
            if witness is None:witness=(a,b,c)
    assert len(allowed)==144 and count
    return dict(rows=rows,six_bin_unsafe_compositions=count,ordered_pairs=len(allowed)**2,
                unsafe_witness=witness)
if __name__=='__main__':print(json.dumps(run(),indent=2))
