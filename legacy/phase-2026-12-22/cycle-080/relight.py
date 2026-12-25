"""Certified full service by reading a stable specimen in a different light."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
W=tuple(product(range(2),range(4)))
H=tuple((w,y) for w in W for y in (0,1))
def answer(w,y,sensor,phase):return y^int(w[0]!=sensor and w[1]==phase)
def solve(reset):
    @lru_cache(None)
    def start(h,worlds):
        if not h:return F(0)
        states=tuple((w,y) for w in worlds for y in (0,1))
        return sum(cost(h,p,states) for p in range(4))/4
    @lru_cache(None)
    def cost(h,p,states):
        # Cost in units of 1/128. Every invoked operation restores illumination.
        options=[]
        if len({y for w,y in states})==1:
            remaining=W if reset else tuple(sorted({w for w,y in states}))
            options.append(start(h-1,remaining))
        for s,j in W:
            a=tuple(row for row in states if answer(*row,s,j))
            if not a or len(a)==len(states):continue
            b=tuple(row for row in states if row not in a)
            options.append(1+int(j!=p)+(len(a)*cost(h,p,a)+len(b)*cost(h,p,b))/len(states))
        return min(options)
    return start
def run():
    mass=0;cost=0
    for (g,d),y,p in product(W,(0,1),range(4)):
        a=answer((g,d),y,0,p);b=answer((g,d),y,1,p)
        fixed=a if a==b else answer((g,d),y,0,(p+1)%4)
        assert fixed==y
        mass+=1;cost+=2+2*(a!=b)
    plan=solve(False);reset=solve(True);out=[]
    for n in (1,2,4,8):
        optimal=plan(n,W)/128;direct=reset(n,W)/128
        out.append(dict(orders=n,adaptive_reading_cost=str(optimal),reset_reading_cost=str(direct),
                        net_full_service=str(F(n,4)-optimal)))
    return dict(individual_world_checks=mass,fixed_method_mean_read_cost=str(F(cost,128*mass)),results=out)
if __name__=='__main__':print(json.dumps(run(),indent=2))
