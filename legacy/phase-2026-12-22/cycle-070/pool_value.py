"""Price actual pooled dispatch and protected priority against the best split auction."""
from functools import lru_cache
from fractions import Fraction as F
from itertools import product
from priority import moves
from auction import value,bid,beta
@lru_cache(None)
def pooled(t,a,b,protect):
    if not t:
        if protect and not (a+b>=4 and min(a,b)>=1):return None
        return bid*(a+b),F(0)
    total=miss=F(0)
    for i,j in product(range(2),repeat=2):
        best=None
        for x,y in product(range(a+1),range(b+1)):
            sold=bid*(a+b-x-y)
            for h,n in product((1,) if protect else (0,1),(0,1)):
                da=i*h+j*n
                for z in moves(x,y,da,h+n-da):
                    child=pooled(t-1,*z,protect)
                    if child is None:continue
                    v=sold+beta*(F(3,4)*(h+n)+child[0])
                    candidate=(v,-(2-h-n+child[1]))
                    if best is None or candidate>best:best=candidate
        if best is None:return None
        total+=best[0]/4;miss-=best[1]/4
    return total,miss
def main():
    split=2*value(4,1,1,F(0),False)
    rows=[]
    for protected in (False,True):
        c,m=pooled(4,2,2,protected)
        rows.append(dict(priority=protected,cash=str(c),miss=str(m),split=str(split),premium_vs_split=str(c-split)))
    return rows
if __name__=='__main__':
    import json
    print(json.dumps(main(),indent=2))
