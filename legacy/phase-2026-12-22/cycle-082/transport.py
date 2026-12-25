"""Late inquiry after uncertain specimen continuity, with exact support and Bayesian costs."""
from collections import defaultdict
from functools import lru_cache
from itertools import product
from math import gcd
from fractions import Fraction as F
import json
from exchange import H,READS,tests,utility,bit
from options import E,K

def late_planner(replace,full_support=False):
    @lru_cache(None)
    def score(rows,slots):
        states=tuple(r for r,w in rows);best=utility(states)[0]
        total=sum(w for r,w in rows)
        if not slots or not total:return best
        for op in READS:
            x=tuple(pair for pair in rows if bit(pair[0],op));y=tuple(pair for pair in rows if not bit(pair[0],op))
            if not x or not y:continue
            p=F(sum(w for r,w in x),total)
            best=min(best,1+p*score(x,slots-1)+(1-p)*score(y,slots-1))
        return best
    @lru_cache(None)
    def value(rows,slots):
        masses=defaultdict(int)
        for f,g,y in rows:
            for z in (0,1):
                masses[f,g,z]+=replace.numerator+2*(replace.denominator-replace.numerator)*(z==y)
        return score(tuple(sorted((r,m) for r,m in masses.items() if m or full_support)),slots)
    return value

def study(replace,owed,early_limit=None,full_support=False):
    late=late_planner(replace,full_support)
    @lru_cache(None)
    def tree(rows,left):
        s=utility(rows)[1]
        best=(late(rows,2),s,F(0));op=None
        def key(z):return z[0]-owed*z[1],-z[1]
        if left:
            for q,x,y,p in tests(rows):
                a=tree(x,left-1)[0];b=tree(y,left-1)[0]
                c,s,n=[p*v+(1-p)*u for v,u in zip(a,b)]
                cand=(E+K+c,s,1+n)
                if key(cand)<key(best):best=cand;op=q
        return best,op
    return tree(H,12 if early_limit is None else early_limit)
def run():
    out=[]
    for e in (F(0),F(1,100),F(1,2),F(1)):
        a,op=study(e,0,1);b,q=study(e,0);h,oq=study(e,12)
        out.append(dict(replacement=e,best_one_read=a,best_unrestricted=b,public_optimal=h,
                        first=q,public_first=oq))
    left={}
    for weight,limit in ((0,1),(0,None),(12,None)):
        value,op=study(F(0),weight,limit,True)
        left[str((weight,limit))]=value
    return dict(rows=out,zero_right_limit=left)
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
