"""Value each possible parcel by actual discounted service, resale and replacement."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
beta=F(4,5)
bid=F(1,4);ask=F(3,8)
@lru_cache(None)
def value(t,a,b,labor,delivery=True):
    if not t:return bid*(a+b)
    total=F(0)
    for d in (0,1):
        best=None
        # Sell or purchase each type at the date's dealer quote after the call is known.
        # Once immediate demands are known, two raw units cover a job and one seed.
        # Beyond today's uses additional purchases simply carry costly outside stock.
        for x,y in product(range(a+3),range(b+3)):
            up=max(0,x-a)+max(0,y-b)
            if up>2 or (up and not delivery):continue
            change=bid*(max(0,a-x)+max(0,b-y))-ask*up
            s=(x,y)
            plans=[(s,F(0))]
            for served in range(1+int(s[d]>0)):
                z=list(s);z[d]-=served
                if served:plans.append((tuple(z),F(3,4)-labor))
                for act in (0,1):
                    if z[1-act]:
                        v=z.copy();v[1-act]-=1;v[act]+=2
                        plans.append((tuple(v),served*F(3,4)-labor))
            for z,c in plans:
                v=change+beta*(c+value(t-1,*z,labor,delivery))
                if best is None or v>best:best=v
        total+=best/2
    return total
def analyze(t,cost):
    base=value(t,2,2,cost)
    empty=value(t,0,0,F(0))
    rows=[]
    for a,b in product(range(3),repeat=2):
        seller=base-value(t,2-a,2-b,cost)
        buyer=value(t,a,b,F(0))-empty
        rows.append((buyer-seller,a,b,seller,buyer))
    full=rows[-1];best=max(z[0] for z in rows)
    return dict(shifts=t,retained_operator_cost=str(cost),best_gain=str(best),
                best_parcels=[(a,b) for g,a,b,_,_ in rows if g==best],
                full_floor=str(full[3]),full_ceiling=str(full[4]),full_gain=str(full[0]))
if __name__=='__main__':print(json.dumps([analyze(t,c) for t in (1,2,4) for c in (F(0),F(3,8),F(1))],indent=2))
