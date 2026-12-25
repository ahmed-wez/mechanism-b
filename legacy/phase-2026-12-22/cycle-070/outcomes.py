"""Score real missed jobs among optimal private policies after delivery has closed."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
from auction import beta,bid,value
import json
@lru_cache(None)
def count(t,a,b):
    if not t:return F(0),F(0)
    bounds=[F(0),F(0)]
    check=F(0)
    for d in (0,1):
        best=None;low=high=None
        for x,y in product(range(a+1),range(b+1)):
            for serve in range(1+int((x,y)[d]>0)):
                z=[x,y];z[d]-=serve
                states=[z]
                for act in (0,1):
                    if z[1-act]:
                        v=z.copy();v[1-act]-=1;v[act]+=2;states.append(v)
                for nxt in states:
                    val=bid*(a+b-x-y)+beta*(serve*F(3,4)+value(t-1,*nxt,F(0),False))
                    if best is not None and val<best:continue
                    l,h=count(t-1,*nxt)
                    l+=1-serve;h+=1-serve
                    if val==best:low=min(low,l);high=max(high,h)
                    else:best=val;low=l;high=h
        check+=best/2;bounds[0]+=low/2;bounds[1]+=high/2
    assert check==value(t,a,b,F(0),False)
    return tuple(bounds)
def main():
    result={}
    for k,sites in [('keep',[(2,2),(0,0)]),('split',[(1,1),(1,1)])]:
        result[k]=[str(sum(count(4,*s)[j] for s in sites)) for j in (0,1)]
    return result
if __name__=='__main__':print(json.dumps(main(),indent=2))
