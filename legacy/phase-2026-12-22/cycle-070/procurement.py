"""Least expected financing cost under a hard five-shift delivery deadline."""
from functools import lru_cache
from fractions import Fraction as F
from itertools import product
import json
from growth import kits
def buy(ids,lease,deposit,strike):
    plans=[]
    for n in range(3):
        for la in range(n+1):
            lb=n-la
            for booked in range(3):
                @lru_cache(None)
                def run(t,a,b,tickets,worlds):
                    if not t:
                        ok=any(a>=k[0]+j[0]+la and b>=k[1]+j[1]+lb and a+b>=9+n for k,j in product(kits,repeat=2))
                        return F(0) if ok else None
                    average=F(0)
                    for d in (0,1):
                        x,y=a-d,b-1+d;opts=[]
                        if min(x,y)<0:return None
                        for v in range(3):
                            u=2-v   # equality of total stock makes two presses mandatory
                            if x<u or y<v:continue
                            mixed=u==v
                            if mixed and 1 in worlds and not tickets:continue
                            conditional=[]
                            for h in worlds:
                                use=int(mixed and h==1)
                                z=run(t-1,x-u+2*v,y-v+2*u,tickets-use,(h,) if mixed else worlds)
                                if z is None:break
                                conditional.append(z+use*strike)
                            if len(conditional)==len(worlds):opts.append(sum(conditional)/len(worlds))
                        if not opts:return None
                        average+=min(opts)/2
                    return average
                z=run(5,2+la,2+lb,booked,ids)
                if z is not None:plans.append((z+n*lease+booked*deposit,n,booked))
    return min(plans)
def main():
    rows=[]
    for lease,deposit,strike in ((F(1,8),F(1,16),F(1,16)),(F(1,32),F(1,16),F(1,16))):
        blind,n,k=buy((0,1),lease,deposit,strike)
        perfect=(buy((0,),lease,deposit,strike)[0]+buy((1,),lease,deposit,strike)[0])/2
        rows.append(dict(seed_rent=str(lease),standby_fee=str(deposit),exercise=str(strike),
                         adaptive=str(blind),borrowed=n,booked=k,free_diagnostic=str(perfect),
                         outside_test_ceiling=str(blind-perfect)))
    return rows
if __name__=='__main__':print(json.dumps(main(),indent=2))
