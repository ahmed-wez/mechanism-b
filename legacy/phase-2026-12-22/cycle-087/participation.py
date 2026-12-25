"""Evaluate a concrete voluntary conveyance and its strongest on-site alternative."""
from fractions import Fraction as F
from itertools import product
import json
from conveyance import optimize
_,_,(u,local,remote,rule)=optimize(2)
activation=sum(F(t>0,16) for l,t in rule.values())
base=F(7,8); increment=u-base
founder=3*increment-F(1,2)
recipient=increment-F(1,2)-activation/4
side=F(21,64)
assert -recipient<side<founder
full=optimize(4)[0]
# A common recipient gate can route home first, then admit up to the live remainder.
central=sum(F(min(q,a+b),64) for q,a,b in product(range(4),repeat=3))
assert full==central
def fmt(**values):return {k:str(v) for k,v in values.items()}
print(json.dumps(fmt(activation=activation,increment=increment,founder_before=founder,
    recipient_before=recipient,total=founder+recipient,transfer=side,founder_after=founder-side,
    recipient_after=recipient+side,unmetered_extra_cash=3*(F(3,2)-remote),
    direct_extra_service=central-u,maximum_extra_joint_cost_direct=4*(central-u),
    revocation_harm_at_one_eighth=remote/8),indent=2))
