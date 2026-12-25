"""Compile recipient-controlled transfer schedules for separated, perishable lots."""
import json
from fractions import Fraction as F
from itertools import combinations, product
from collections import Counter
MAX=3
UNIFORM=(1,1,1,1)
def pmf(weights):
    return [(i,F(w,sum(weights))) for i,w in enumerate(weights) if w]
def evaluate(menu, quotas=UNIFORM, home=UNIFORM, away=UNIFORM, drop=F(0)):
    # All three random variables are independent. The remote stop opens once,
    # by at most the witnessed message amount, before its mechanical reset.
    schedule={}; useful=F(0); remote=F(0); home_total=F(0)
    for q,p in pmf(quotas):
        for a,pa in pmf(home):
            choices=[]
            for t in menu:
                if t>q: continue
                local=min(a,q-t)
                r=(1-drop)*sum(pb*min(b,t) for b,pb in pmf(away))
                choices.append((local+r,local,t,r))
            if not choices:return None
            value,local,t,r=max(choices)
            schedule[(q,a)]=(local,t)
            useful+=p*pa*value; remote+=p*pa*r; home_total+=p*pa*local
            for b,pb in pmf(away):
                assert local+min(b,t)<=q
    return useful,home_total,remote,schedule
def optimize(size,**kwargs):
    rows=[]
    for menu in combinations(range(MAX+1),size):
        r=evaluate(menu,**kwargs)
        if r:rows.append((r[0],menu,r))
    return max(rows,key=lambda x:x[0])
def quota_only():
    val=F(0)
    for q,p in pmf(UNIFORM):
        val+=p*max(sum(pa*pb*(min(a,q-t)+min(b,t)) for a,pa in pmf(UNIFORM) for b,pb in pmf(UNIFORM)) for t in range(q+1))
    return val
def summarize(r):
    _,menu,(u,h,b,s)=r
    return dict(menu=menu,useful=str(u),home=str(h),remote=str(b),
                schedules=[dict(q=q,home_demand=a,served_here=l,remote_cap=t) for (q,a),(l,t) in s.items()])
def stale():
    # Old permission of three was issued to BOTH venues, then the home sees the live quota.
    total=excess=legal=F(0)
    for q,a,b in product(range(4),repeat=3):
        issued=min(q,a)+b
        total+=F(issued,64);excess+=F(max(0,issued-q),64);legal+=F(min(issued,q),64)
    return dict(total=str(total),excess=str(excess),authorized=str(legal))
if __name__=='__main__':
    print(json.dumps(dict(frontier=[summarize(optimize(m)) for m in range(1,5)],
          quota_only=str(quota_only()),stale=stale(),dropped=summarize(optimize(2,drop=F(1,4)))),indent=2))
