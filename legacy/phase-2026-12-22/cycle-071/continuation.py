"""Price an indivisible downstream order from physical fulfillment rather than a viability bonus."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from dispatch import beta,bid,viable
from bargain import tick_actions
import json
@lru_cache(None)
def contract(k,a,b,prize,source=False,monotype=False):
    # One non-storable order per shift. The final customer pays only for the whole lot.
    # Scrap can be sold now; the owner may abandon the contract at any point.
    if not k:return bid*(a+b)+prize
    raw=bid*(a+b)
    total=F(0)
    for d in ((0,) if monotype else range(2)):
        best=raw # idle manufacturing for scrap alone earns at most an extra charge per shift;
        # include that continuation explicitly, with prize forfeited.
        for x in range(a+1+2*source):
            for y in range(b+1+2*source):
                buy=max(0,x-a)+max(0,y-b)
                if buy>2:continue
                sold=bid*(max(0,a-x)+max(0,b-y))-F(3,8)*buy
                for serve in (0,1):
                    z=[x,y];z[d]-=serve
                    if min(z)<0:continue
                    states=[z]
                    for act in (0,1):
                        if z[1-act]:
                            nxt=z.copy();nxt[1-act]-=1;nxt[act]+=2;states.append(nxt)
                    for nxt in states:
                        best=max(best,sold+beta*contract(k-1,*nxt,prize if serve else 0,source,monotype))
        total+=best if monotype else best/2
    return total
def compare(k,prize,inc=F(1),new=F(1,4),source=False,monotype=False):
    # Terminal successor can decline, acquire independent inputs only before the modeled closure,
    # or dispatch its own press. The current owner can always liquidate.
    unit=80*20**k
    @lru_cache(None)
    def terminal(a,b):
        v=max(bid*(a+b),contract(k,a,b,prize,source,monotype)-contract(k,0,0,prize,source,monotype))
        q=v*unit
        assert q.denominator==1
        return int(q)
    results=[]
    for enforce in (False,True):
        @lru_cache(None)
        def rec(t,a,b):
            if not t:
                if enforce and not viable(a,b):return None
                return terminal(a,b)
            size=20**(t-1);total=0
            for i,j in product(range(2),repeat=2):
                opts=[]
                for s,h,n,x,y in tick_actions(a,b,i,j):
                    if enforce and not h:continue
                    child=rec(t-1,x,y)
                    if child is None:continue
                    earned=int(unit*((F(3,4)+inc)*h+(F(3,4)+new)*n))
                    opts.append((s*(unit//80))*size*20+16*(earned*size+child))
                if not opts:return None
                total+=max(opts)
            assert total%4==0
            return total//4
        results.append(F(rec(4,2,2),unit*20**4))
    return dict(future_orders=k,completion_payment=str(prize),gap=str(results[0]-results[1]))
def main():
    return [compare(k,p) for k in (1,2,3) for p in (1,4,16)]
if __name__=='__main__':print(json.dumps(main(),indent=2))
