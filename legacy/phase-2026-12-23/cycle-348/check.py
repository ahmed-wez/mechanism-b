"""Verify minimum depths via feasibility at each fixed budget, using bit masks."""
from itertools import product,permutations,combinations_with_replacement
from collections import Counter
from functools import lru_cache
from fractions import Fraction as F
import json
out=json.load(open('boundary.json'))
for loss,key in [(False,'permuted_floors'),(True,'including_loss')]:
    hist=Counter()
    for b in combinations_with_replacement(range(1,6),3):
        tasks=set(permutations(b))
        if loss:tasks.add((0,0,0))
        for record in combinations_with_replacement([0,*range(max(b)+1,6)],3):
            worlds=list(product(*[[v] if v else list(range(1,max(b)+1)) for v in record]))
            masks=[[],[]]
            for f in tasks:
                by_role=[[0]*3 for _ in range(2)]
                for i,w in enumerate(worlds):
                    gains=[max(0,u-v) for u,v in zip(w,f)]
                    cash=[abs(u-3) if v else 0 for u,v in zip(w,gains)]
                    for role,vals in enumerate((gains,cash)):
                        for j,v in enumerate(vals):
                            if v==max(vals):by_role[role][j]|=1<<i
                for role in range(2):masks[role].append(by_role[role])
            worldmask=(1<<len(worlds))-1
            branches=[[sum(1<<i for i,w in enumerate(worlds) if w[j]==z) for z in range(1,6)] for j in range(3)]
            ds=[]
            for req in [masks[0],masks[1],masks[0]+masks[1]]:
                @lru_cache(None)
                def feasible(S,budget):
                    if all(any(S&~v==0 for v in candidates) for candidates in req):return True
                    if budget==0:return False
                    return any(all(feasible(S&v,budget-1) for v in branch if S&v)
                               for branch in branches if all(S&v!=S for v in branch))
                ds.append(next(k for k in range(4) if feasible(worldmask,k)))
            hist['/'.join(map(str,ds))]+=1
    assert dict(hist)==out[key]['depth_histogram']
tally=[0,0,0];n=0
for a,b in product((1,2),repeat=2):
    for f in set(permutations((1,1,2))):
        s=(a,b,3)
        h=[max(0,x-y) for x,y in zip(s,f)];p=[abs(x-3)*int(x>y) for x,y in zip(s,f)]
        blind=next(i for i in (0,1) if f[i]==1)
        tally[0]+=p[blind];tally[1]+=max(p);tally[2]+=max(h)-h[blind];n+=1
assert [F(x,n) for x in tally]==[F(1,2),F(7,12),F(7,6)]
print('All 420 finite depth profiles verified. Exceptional record private returns and beneficiary opportunity cost checked by exact enumeration.')
