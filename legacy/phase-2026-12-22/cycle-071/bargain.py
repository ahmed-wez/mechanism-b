"""Cash-surplus frontier, separating current coverage from the terminal user's actual option."""
from functools import lru_cache
from fractions import Fraction as F
from itertools import product
import json
from dispatch import actions,viable
from auction import value
@lru_cache(None)
def end(a,b,kind):
    raw=F(a+b,4)
    if kind=='scrap':return raw
    delivery=kind=='dealer'
    # Independent operator owns its press, receives a real order and can trade raw stocks.
    # The seller can recover scrap even if the new operator refuses.
    return max(raw,value(1,a,b,F(0),delivery)-value(1,0,0,F(0),delivery))
@lru_cache(None)
def tick_actions(a,b,i,j):
    return [(int(s*80),h,n,x,y) for s,h,n,x,y in actions(a,b,i,j)]

def solve(inc,new,kind,g):
    # One-period terminal bids lie on a 1/80 money grid.
    unit=80
    gains={(h,n):int((F(3,4)*(h+n)+inc*h+new*n)*unit) for h,n in product(range(2),repeat=2)}
    assert all((w*unit).denominator==1 for w in (inc,new))
    @lru_cache(None)
    def rec(t,a,b):
        if not t:
            if g[1] and not viable(a,b):return None
            q=end(a,b,kind)*unit;assert q.denominator==1
            return int(q)
        denominator=20**(t-1)
        total=0
        for i,j in product(range(2),repeat=2):
            opts=[]
            for sale,h,n,x,y in tick_actions(a,b,i,j):
                if g[0] and not h:continue
                ch=rec(t-1,x,y)
                if ch is None:continue
                opts.append(sale*20*denominator+16*(gains[h,n]*denominator+ch))
            if not opts:return None
            total+=max(opts)
        assert total%4==0
        return total//4
    return F(rec(4,2,2),80*20**4)
def main():
    rows=[]
    for inc,new in ((F(1,4),F(0)),(F(1,4),F(1,4)),(F(1),F(1,4))):
        for k in ('scrap','dealer','closed'):
            vals=[solve(inc,new,k,g) for g in ((0,0),(1,0),(1,1))]
            rows.append(dict(inc=str(inc),new=str(new),market=k,free=str(vals[0]),current=str(vals[1]),
                             joint=str(vals[2]),release_value=str(vals[0]-vals[2]),
                             terminal_waiver=str(vals[1]-vals[2])))
    return rows
if __name__=='__main__':print(json.dumps(main(),indent=2))
