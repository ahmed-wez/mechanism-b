"""What can an externally observable fee certify about the replacement venue?"""
from fractions import Fraction as F
from itertools import product
import json
from stock import N,outcomes
from residual import residual_groups,worst
def loss(f):
    return sum(p*worst(d,N,f) for p,d in residual_groups(0,'fixed'))
def qualify(route_fees,blocks,available,bid):
    # Payable bid for a concurrent idle-bay job. Each blocked route forgoes the bid.
    return min(f+bid*b for f,b,on in zip(route_fees,blocks,available) if on)
def trials():
    fee=(F(1,5),F(1,10));bid=F(1,2)
    rows=[]
    for primary,other,copy in product((False,True),repeat=3):
        available=(True,copy)
        fixture=(primary,other);obs=[]
        for i,on in enumerate(available):
            if on:
                # A mock load physically claims its route while the lessee attempts collection.
                successful_pickup=not fixture[i]
                obs.append((i,int(successful_pickup)))
        recovered=tuple(not dict(obs).get(i,1) for i in range(2))
        certified=qualify(fee,recovered,available,bid)
        assert certified==qualify(fee,fixture,available,bid)
        rows.append(dict(blocked=fixture,copy=copy,observations=obs,lower=str(certified),
             approved_cap_only=certified>=F(3,5)))
    return rows
def run():
    lo,hi=F(0),F(15)
    while hi-lo>F(1,1000000):
        mid=(hi+lo)/2
        if loss(mid)>F(15,32):lo=mid
        else:hi=mid
    return dict(robust_boundary_bracket=list(map(str,(lo,hi))),
                cap_fee_pass_private_record_loss=str(loss(F(3,5))),
                unobserved_cost=[dict(receipt='1/5',internal=str(u),net=str(F(15,32)-outcomes(0,'fixed',F(1,5)+u)['loss'])) for u in (F(39,100),F(2,5))],
                assays=trials())
if __name__=='__main__':print(json.dumps(run(),indent=2))
