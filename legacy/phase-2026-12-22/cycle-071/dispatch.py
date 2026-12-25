"""Dispatch counting cash and both users' service; choose public randomized labels on ties."""
from functools import lru_cache
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-070'))
from priority import moves
beta=F(4,5);bid=F(1,4)
def viable(a,b):return int(a+b>=4 and min(a,b)>=1)
@lru_cache(None)
def actions(a,b,i,j):
    best={}
    for x,y in product(range(a+1),range(b+1)):
        sale=bid*(a+b-x-y)
        for h,n in product(range(2),repeat=2):
            d=i*h+j*n
            for z in moves(x,y,d,h+n-d):
                key=(h,n,*z)
                best[key]=max(sale,best.get(key,-1))
    return [(s,*k) for k,s in best.items()]
def planner(w=(0,0,0),protected=(False,False),favor=0):
    # Vector: owner receipts, discounted incumbent and newcomer jobs, terminal viable-stock indicator.
    @lru_cache(None)
    def solve(t,a,b):
        if not t:
            ok=viable(a,b)
            if protected[1] and not ok:return None
            return (bid*(a+b),F(0),F(0),F(ok))
        out=[F(0)]*4
        for i,j in product(range(2),repeat=2):
            options=branch(t,a,b,i,j)
            if not options:return None
            for k in range(4):
                out[k]+=sum(v[k] for v in options)/(4*len(options))
        return tuple(out)
    @lru_cache(None)
    def branch(t,a,b,i,j):
        best=None;opts=[]
        for s,h,n,x,y in actions(a,b,i,j):
            if protected[0] and not h:continue
            ch=solve(t-1,x,y)
            if ch is None:continue
            v=(s+beta*(F(3,4)*(h+n)+ch[0]),beta*(h+ch[1]),beta*(n+ch[2]),beta*ch[3])
            score=(sum(z*u for z,u in zip(v,(1,*w))),favor*v[1])
            if best is None or score>best:best=score;opts=[v]
            elif score==best:opts.append(v)
        return opts
    return solve
def main():
    rows=[]
    for f in (-1,0,1):
        for g in ((False,False),(True,False),(False,True),(True,True)):
            rows.append(dict(favor=f,rule=g,values=list(map(str,planner(protected=g,favor=f)(4,2,2)))))
    return rows
if __name__=='__main__':print(json.dumps(main(),indent=2))
