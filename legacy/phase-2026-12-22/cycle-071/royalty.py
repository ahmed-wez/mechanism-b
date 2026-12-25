"""Exact marginal royalty needed to make the incumbent's four deliveries cash-optimal."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from bargain import tick_actions
from continuation import contract
from dispatch import bid,viable
import json
def select(price,protected=False,new=F(0)):
    unit=80*20**3*price.denominator*new.denominator
    @lru_cache(None)
    def rec(t,a,b):
        if not t:
            if protected and not viable(a,b):return None
            end=max(bid*(a+b),contract(3,a,b,16)-contract(3,0,0,16))
            return int(unit*end),0,1-viable(a,b)
        val=service=bad=0;size=20**(t-1)
        for i,j in product(range(2),repeat=2):
            top=None
            for s,h,n,x,y in tick_actions(a,b,i,j):
                if protected and not h:continue
                z=rec(t-1,x,y)
                if z is None:continue
                money=s*(unit//80)*20*size+16*(int(unit*(F(3,4)*(h+n)+price*h+new*n))*size+z[0])
                served=16*(unit*h*size+z[1])
                breaches=4**(t-1) if not h else z[2]
                r=money,-served,breaches
                if top is None or r>top:top=r
            if top is None:return None
            val+=top[0];service-=top[1];bad+=top[2]
        assert val%4==service%4==0
        return val//4,service//4,bad
    a,b,c=rec(4,2,2);div=unit*20**4
    return F(a,div),F(b,div),c
def run(new=F(0)):
    p=F(0);steps=[]
    safe,all_jobs,_=select(p,True,new)
    for _ in range(20):
        v,s,b=select(p,new=new)
        steps.append(dict(price=str(p),cash_with_royalty=str(v),incumbent_service=str(s),worst_breaches=b))
        if v==safe+p*all_jobs:break
        assert s<all_jobs
        p+=(v-safe-p*all_jobs)/(all_jobs-s)
    else:raise AssertionError('no boundary')
    # Maximum price individually worthwhile against the opt-out most favorable to incumbent.
    ceiling=(all_jobs-F(1288,625))/all_jobs
    return dict(steps=steps,critical=str(p),participation_ceiling=str(ceiling),
                example={str(t):[str(x) for x in select(t,new=new)] for t in (F(1,8),F(1,4),F(1,2))})
if __name__=='__main__':print(json.dumps({str(n):run(n) for n in (F(0),F(1,4))},indent=2))
