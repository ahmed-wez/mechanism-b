"""Risk-neutral operating decisions, updating beliefs on real production outcomes."""
from functools import lru_cache
from itertools import product
from fractions import Fraction as F
from assay import run_press
import json

def optimize(T,lost,repair,prep_cost=4,seed=8,known=(0,1),spot=None,limit=4,force=False):
    # Money is in sixteenths; scores sum across equiprobable surviving worlds.
    def choose(rows):return min(rows,key=lambda z:(z[0],z[1]))
    def branch(s,prev,act,ids,continuation):
        grouped={}
        for h in ids:
            nxt,_=run_press(s,prev,act,{2} if h else set())
            grouped.setdefault(nxt,[]).append(h)
        result=[continuation(nxt,tuple(j)) for nxt,j in grouped.items()]
        return sum(v[0] for v in result),sum(v[1] for v in result)
    @lru_cache(None)
    def operate(t,a,b,prev,ids):
        n=len(ids)
        if not t:return 0,0,'end'
        if max(a,b)>2*t:return operate(t,min(2*t,a),min(2*t,b),prev,ids)
        # Independently retained original line can cover all remaining service.
        rows=[(n*(12+5*t),0,'legacy lease')]
        if 1 in ids:
            c,l,_=operate(t,a,b,prev,(0,))
            rows.append((n*(repair+c),n*l,'replace changeover fixture'))
        for u,v in product(range(min(1,a)+1),range(min(1,b)+1)):
            missing=2-u-v
            use_spot=spot is not None and spot<=lost
            immediate=n*missing*(spot if use_spot else lost)
            loss=0 if use_spot else n*missing
            s=a-u,b-v
            c,l,_=operate(t-1,*s,prev,ids)
            rows.append((immediate+c,loss+l,'idle'))
            for act in (0,1):
                if not s[1-act]:continue
                c,l=branch(s,prev,act,ids,lambda nxt,j:operate(t-1,*nxt,act,j))
                rows.append((immediate+c,loss+l,'produce '+str(act)))
        return choose(rows)
    @lru_cache(None)
    def cut(a,b,prev,ids):
        rows=[]
        for x in range(9):
            for y in range(9-x):
                c,l,_=operate(T,a+x,b+y,prev,ids)
                rows.append((c+len(ids)*seed*(x+y),l,f'cut over with order {x},{y}'))
        return choose(rows)
    @lru_cache(None)
    def prep(left,a,b,prev,ids):
        rows=[cut(a,b,prev,ids)]
        if left and 1 in ids:
            c,l,_=prep(left,a,b,prev,(0,))
            rows.append((len(ids)*(c+repair),len(ids)*l,'replace during preparation'))
        if left:
            for act in (0,1):
                s=[a,b];buy=int(s[1-act]==0);s[1-act]+=buy
                c,l=branch(s,prev,act,ids,lambda nxt,j:prep(left-1,*nxt,act,j))
                rows.append((len(ids)*(prep_cost+seed*buy)+c,l,f'prepare {act}'))
        return choose(rows)
    if force:
        from assay import execute
        scores=[]
        for h in known:
            stock,_=execute((0,1,1,0),{2} if h else set())
            scores.append(cut(*stock,0,(h,)))
        cost=sum(v[0]+4*prep_cost for v in scores);loss=sum(v[1] for v in scores)
        first='commission with full transition assay'
    else:
        cost,loss,first=prep(limit,0,1,0,known)
    return dict(shifts=T,lost_margin=str(F(lost,16)),repair=str(F(repair,16)),prep_cost=str(F(prep_cost,16)),
                prior=list(known),prep_limit=limit,spot=str(F(spot,16)) if spot is not None else None,
                cost=str(F(cost,16*len(known))),miss=str(F(loss,len(known))),first=first)
def main():
    return [optimize(t,m,r,limit=n,spot=s) for t,m,r,n,s in (
        (8,16,20,4,None),(8,16,20,0,None),(16,16,20,4,None),(16,16,20,0,None),
        (16,16,48,4,None),(16,4,48,4,None),(16,16,48,4,6))]
if __name__=='__main__':print(json.dumps(main(),indent=2))
