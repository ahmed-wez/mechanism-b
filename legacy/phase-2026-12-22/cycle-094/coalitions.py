"""Evaluate every original-holder waiver coalition and every exposed triple."""
from fractions import Fraction as F
from itertools import product
import json

def audit(payments,loss):
    values=[]
    for exempt in range(4):
        for membership in product((False,True),repeat=4):
            cost=sum(loss(i,exempt) if membership[i] else payments(i,exempt) for i in range(4))
            values.append(5-cost)
    return max(values)

def exposed(i,e): return 3*int(i!=e)
def worst(rate,refund):
    return audit(lambda i,e:rate*refund*int(i!=e),exposed)
rows={
    'delivery_backed':worst(1,2),
    'even_unconditional_distribution':audit(lambda i,e:F(3,2),exposed),
    'fallible_delivery_witness':worst(F(3,4),2),
    'fallible_larger_bond':worst(F(3,4),F(5,2)),
    'zero_coverage':worst(0,2),
    'hidden_welfare_loss':audit(lambda i,e:0,exposed),
    'paid_from_premia_only':worst(1,1),
}
assert rows==dict(zip(rows,[-1,F(1,2),F(1,2),-F(5,8),5,5,2]))
print(json.dumps(dict(worst_joint_gain={k:str(v) for k,v in rows.items()},
    owner_participation=str(6+3-F(17,2)), individual_participation=str(F(9,8)-F(3,4)),
    immediate_own_capital=3, total_collateral=6),indent=2))
