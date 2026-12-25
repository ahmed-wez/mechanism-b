"""Price full outside coverage against every adaptive replan, including randomized mixes."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
from exchange import H,tests,late,utility
from options import E,K

def outcomes(slots):
    @lru_cache(None)
    def enum(rows):
        n=len(rows);p=utility(rows)[1];key=(n*int(4*p),n*int(p==F(3,4)))
        opts={key:n*late(rows,slots)}
        for op,x,y,_ in tests(rows):
            for ((s1,t1),c1),((s2,t2),c2) in product(enum(x).items(),enum(y).items()):
                k=(s1+s2,t1+t2);c=n*(E+K)+c1+c2
                if k not in opts or c<opts[k]:opts[k]=c
        return opts
    return [(F(s,4*len(H)),F(t,len(H)),v/len(H)) for (s,t),v in enum(H).items()]
def run():
    out=[]
    for l in range(4):
        points=outcomes(l);full=min(c for s,t,c in points if t==1)
        k=max((full-c)/(F(3,4)-s) for s,t,c in points if t<1)
        rows=[]
        for m in (1,3,5,12):
            mincost=min(c-m*s for s,t,c in points)
            cash=min(c-m*s for s,t,c in points if t==1)
            bond=max([F(0)]+[(cash-(c-m*s))/(1-t) for s,t,c in points if t<1])
            rows.append(dict(orders=m,profitable_joint_deviation=cash-mincost,
                             compensated_coverage=sorted({s for s,t,c in points if c-m*s==mincost}),bond=bond))
        out.append(dict(late_slots=l,threshold=k,full_effective_cost=full,claimants=rows))
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
