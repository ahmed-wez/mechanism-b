"""Enumerate deterministic public evidence partitions. Construct cash-feasible direct trades."""
from fractions import Fraction as F
from functools import lru_cache
import json
from scipy.optimize import linprog
from rights import audit

def trade(v,c):
    pairs=[(i,j) for i,a in enumerate(v) for j,b in enumerate(c) if a>b]
    def q(i,j): return int(v[i]>c[j])
    rows=[];bounds=[]
    for i,a in enumerate(v):
        for k in range(len(v)):
            rows.append([int(h==i)-int(h==k) for h,j in pairs])
            bounds.append(sum(a*(q(i,j)-q(k,j)) for j in range(len(c))))
    for j,b in enumerate(c):
        for k in range(len(c)):
            rows.append([int(l==k)-int(l==j) for h,l in pairs])
            bounds.append(sum(b*(q(i,k)-q(i,j)) for i in range(len(v))))
    r=linprog([0]*len(pairs),A_ub=rows,b_ub=bounds,bounds=[(c[j],v[i]) for i,j in pairs])
    if not r.success: return None
    x=[F(float(t)).limit_denominator(100000) for t in r.x]
    assert all(c[j]<=t<=v[i] for (i,j),t in zip(pairs,x))
    assert all(sum(a*b for a,b in zip(row,x))<=z for row,z in zip(rows,bounds))
    return {f'{i},{j}':str(t) for (i,j),t in zip(pairs,x)}

def run():
    n=8; values=[F(2*i+1,16) for i in range(n)]
    feasible=set(); max_size=0
    for mask in range(1,1<<n):
        costs=[F(j,8) for j in range(n) if mask>>j&1]
        _,gap=audit(values,costs,lambda a,b:a>b)
        if gap<=0:
            feasible.add(mask);max_size=max(max_size,len(costs))
    @lru_cache(None)
    def categories(mask):
        if not mask:return 0
        return 1+min(categories(mask^s) for s in feasible if s&mask==s)
    plans={}
    for j in range(0,8,2):
        plans[j]=trade(values,[F(j,8),F(j+1,8)])
        assert plans[j] is not None
    return dict(feasible_nonempty_cells=len(feasible),largest_feasible_cell=max_size,
                minimum_public_categories=categories(255),pair_prices=plans)
if __name__=='__main__':print(json.dumps(run(),indent=2))
