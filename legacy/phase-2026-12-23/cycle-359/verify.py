"""Independent scalar optimization by posterior subsets represented as binary masks."""
from fractions import Fraction as F
from functools import cache
from itertools import product
import json
def solve(lam):
    rules=list(product(range(3),repeat=4))
    @cache
    def dp(mask):
        worlds=[i for i in range(16) if mask>>i&1]
        candidates=[]
        for a,b,c,d in rules:
            score=bad=0
            for u,v,k in [(a,c,0),(a,d,1),(b,c,2),(b,d,3)]:
                if 2 in (u,v):continue
                hits=sum((w>>k&1)==(u^v) for w in worlds)
                bad+=len(worlds)-hits
                score+=hits
            candidates.append((score-lam*bad,bad,bad))
        for k in range(4):
            subsets=[sum(1<<w for w in worlds if (w>>k&1)==z) for z in (0,1)]
            if min(subsets)>0:
                (v,l,h),(w,m,n)=map(dp,subsets)
                candidates.append((v+w-F(len(worlds),4),l+m,h+n))
        top=max(t[0] for t in candidates)
        return top,min(l for v,l,h in candidates if v==top),max(h for v,l,h in candidates if v==top)
    return dp(65535)
for lam in [F(149,100),F(3,2),F(151,100),F(16)]:
    val,lo,hi=solve(lam)
    print(lam,val/16,F(lo,16),F(hi,16))
    if lam>F(3,2):assert val==32 and hi==0
    if lam==F(3,2):assert lo==0 and hi==8
    if lam<F(3,2):assert lo>0
