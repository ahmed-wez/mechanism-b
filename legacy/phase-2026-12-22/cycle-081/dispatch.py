"""Exact inquiry planner for independently operated receivers sharing one fault phase."""
from functools import lru_cache
from fractions import Fraction as F
from itertools import product
from math import gcd
import json
# Occurrence of local reader identity and parcel position is independent at each receiver.
# Native illumination is restored after each shifted read, charged one unit extra.
def read(f,g,y,j,l):
    return y ^ int(j!=g and l==f)
def normalize(weights):
    d=0
    for w in weights:d=gcd(d,w)
    return tuple(w//d for w in weights)
INITIAL=(1,1,1,0)
def solver():
    @lru_cache(None)
    def start(n,weights):
        if not n:return F(0)
        rows=tuple((f,g,y,w) for f,w in enumerate(weights) if w for g,y in product(range(2),repeat=2))
        return sum(step(n,p,rows) for p in range(4))/4
    @lru_cache(None)
    def step(n,p,rows):
        opts=[]
        if len({y for f,g,y,w in rows})==1:
            mass=[sum(w for f,g,y,w in rows if f==i) for i in range(4)]
            opts.append(start(n-1,normalize(mass)))
        tot=sum(w for f,g,y,w in rows)
        for j,l in product(range(2),range(4)):
            yes=tuple(r for r in rows if read(*r[:3],j,l))
            if not yes or yes==rows:continue
            no=tuple(r for r in rows if r not in yes)
            v=sum(r[-1] for r in yes)
            opts.append(1+int(l!=p)+(v*step(n,p,yes)+(tot-v)*step(n,p,no))/tot)
        return min(opts)
    return start

def run():
    opt=solver();rows=[]
    for n in range(1,6):
        exact=opt(n,INITIAL)
        commissioned=F(10,3)+F(5*n,4)
        rows.append(dict(orders=n,isolated=F(7*n,4),public_history=exact,
                         advance_commission=commissioned,known_phase=F(5*n,4)))
    # Verify the inherited normal setting by actual agreement, and the learned
    # portable commissioning procedure with two independent sensor mountings.
    openings=probes=checks=0
    for f,g,y in product(range(3),range(2),range(2)):
        assert read(f,g,y,0,3)==read(f,g,y,1,3)
        remaining={0,1,2}
        for l in (0,1):
            probes+=2
            if read(f,g,y,0,l)!=read(f,g,y,1,l):
                remaining={l};break
            remaining.remove(l)
        learned=remaining.pop()
        for local,current,load in product(range(2),range(4),range(2)):
            lighting=3 if current==learned else current
            assert read(f,local,load,0,lighting)==load
            checks+=1
    assert F(probes,12)==F(10,3)
    return dict(table=rows,distinct_transfer_checks=checks,opened_customer_parcels=openings)
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
