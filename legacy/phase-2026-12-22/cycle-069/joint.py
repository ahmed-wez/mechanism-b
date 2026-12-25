"""Buy only those joint tests or inputs that change a two-descendant procurement."""
from itertools import combinations
from fractions import Fraction as F
from functools import lru_cache
from pooled import successors
import json
def kernel(available,cap=14):
    safe={(a,b) for a in range(cap+1) for b in range(cap+1-a)}
    while True:
        keep=set()
        for a,b in safe:
            for d in range(3):
                options=successors(2,a,b,d)
                permitted={q for q in options if sum(q)<a+b or
                           (q[0]-(a-d-2))//3 in available}
                if not permitted&safe:break
            else:keep.add((a,b))
        if keep==safe:return min(map(sum,safe),default=None)
        safe=keep
def main():
    modes=[frozenset(i for i in range(3) if mask>>i&1) for mask in range(8)]
    req={M:kernel(M) for M in modes}
    seed=F(1,4)
    # Four equally likely sites. One fault or no fault. Each independent local press
    # can always be acquired in the external alternative (two presses and local stocks).
    cases=[frozenset({0,1,2}),frozenset({0,2}),frozenset({1,2}),frozenset({0,1})]
    # Independent local plant uses eight seeds plus 1/4 isolation hardware. Central
    # coupling costs 1/16. Prices are net capital charges over one service contract.
    local=8*seed+F(1,4)
    def total(M):return req[M]*seed+F(1,16) if req[M] is not None else None
    @lru_cache(None)
    def plan(ids,fee):
        possible=[req[cases[i]] for i in ids]
        best=(local,'local',F(0))
        if None not in possible:
            joint=max(possible)*seed+F(1,16)
            if joint<best[0]:best=(joint,'pool',F(0))
        for k in range(3):
            yes=tuple(i for i in ids if k in cases[i]);no=tuple(i for i in ids if i not in yes)
            if not no or not yes:continue
            x,y=plan(yes,fee),plan(no,fee)
            cost=fee+(len(yes)*x[0]+len(no)*y[0])/len(ids)
            if cost<best[0]:best=(cost,'test '+str(k),1+(len(yes)*x[2]+len(no)*y[2])/len(ids))
        return best
    return dict(minimum_stocks={str(sorted(M)):s for M,s in req.items()},
                local=str(local),oracle=str(sum(min(local,total(M)) if total(M) is not None else local for M in cases)/4),
                investigation=[dict(unit=str(f),cost=str(c),first=a,expected_tests=str(n))
                               for f in (F(1,64),F(1,16),F(1,8))
                               for c,a,n in [plan(tuple(range(4)),f)]])
if __name__=='__main__':print(json.dumps(main(),indent=2))
