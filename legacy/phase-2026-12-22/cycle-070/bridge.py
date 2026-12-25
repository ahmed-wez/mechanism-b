"""Distinguish temporary material loans from a temporary shared-equipment upgrade."""
from functools import lru_cache
from itertools import product
from growth import kits
import json
def test(seed,loan,passes,T):
    @lru_cache(None)
    def win(t,a,b,tickets):
        if not t:
            return any(a>=k[0]+j[0]+loan[0] and b>=k[1]+j[1]+loan[1] and
                       a+b>=9+sum(loan) for k,j in product(kits,repeat=2))
        for d in range(2):
            x,y=a-d,b-1+d
            if min(x,y)<0:return False
            if not any(win(t-1,x-u+2*v,y-v+2*u,tickets-int(u==v==1))
                       for u in range(min(2,x)+1) for v in range(min(2-u,y)+1)
                       if tickets or (u,v)!=(1,1)):return False
        return True
    return win(T,seed[0]+loan[0],seed[1]+loan[1],passes)
def main():
    rows=[]
    for loan,p in [((0,0),1),((0,0),2),((1,0),0),((0,1),0),((1,1),0),((2,0),0)]:
        row=[]
        for s in kits:row.append(next((t for t in range(5,10) if test(s,loan,p,t)),None))
        rows.append(dict(loan=loan,temporary_mixed_shifts=p,minimum_by_seed=row))
    return rows
if __name__=='__main__':print(json.dumps(main(),indent=2))
