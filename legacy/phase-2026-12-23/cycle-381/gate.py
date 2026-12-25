"""Lexicographically optimize the submitting scientist with full knowledge of downstream verification."""
from validate import base,exact_physical_weights,pairs
from functools import lru_cache
from fractions import Fraction as F
import json

def solve(row):
    law=exact_physical_weights();worlds=tuple(w for w,m in enumerate(law) if m);n=int(sum(law));risk=row['assignment']
    @lru_cache(None)
    def split(g):
        return [(l,r) for i in range(8) for l in [tuple(w for w in g if not w&(1<<i))]
                for r in [tuple(w for w in g if w&(1<<i))] if l and r]
    @lru_cache(None)
    def mass(g):return sum(int(law[w]) for w in g)
    @lru_cache(None)
    def values(w,act):
        us=[(w>>(2*a-2))&1 for a in act if a];h=any(w&(1<<risk[a-1]) for a in act if a)
        best=2*int(any(w&(1<<(2*i)) and not w&(1<<risk[i]) for i in range(4)))
        return h,sum(us)*(not h),best
    @lru_cache(None)
    def guard(g,act):
        vals=[values(w,act) for w in g]
        if not any(a for a,b,c in vals) or not any(b for a,b,c in vals):return 0
        return mass(g)+min(guard(l,act)+guard(r,act) for l,r in split(g))
    @lru_cache(None)
    def plan(g):
        options=[]
        for a in pairs:
            if all(values(w,a)[1]==values(w,a)[2] for w in g):
                options.append((0,guard(g,a)))
        for l,r in split(g):
            x=plan(l);y=plan(r);options.append(tuple(mass(g)+a+b for a,b in zip(x,y)))
        return min(options)
    a,b=plan(worlds)
    assert F(a,n)==F(row['guard']['original'])
    assert F(row['joint'])<=F(b,n)<=F(row['guard']['optimal_retrofit'])
    return dict(pair=risk,private_first=str(F(a,n)),best_total=str(F(b,n)),joint=row['joint'])
if __name__=='__main__':print(json.dumps([solve(r) for r in json.loads((base/'results.json').read_text())],indent=1))
