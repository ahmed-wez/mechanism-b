"""Temporal commitment, billable useful service and strategic access to its evidence."""
from fractions import Fraction as F
from itertools import product
import json

P=F(3,4); V=F(3,4); COST=F(1,4)
def route(horizon,mode):
    # Per true high applicant: success probability, expected cost and service gain.
    if mode=='choice':return F(1),F(0),horizon*V
    if mode=='one_read':return P,COST,P*horizon*V
    raise ValueError(mode)
def bounds(horizon,mode):
    success,cost,gross=route(horizon,mode)
    # Pay only on verified/selected successful activation. E[K]=1.
    buyer_cap=(gross-cost)/success
    blind_min=F(3,4)/success
    informed_min=F(3,2)/success
    return dict(horizon=horizon,mode=mode,buyer_cap=str(buyer_cap),blind_min=str(blind_min),
                informed_min=str(informed_min),blind_strict=buyer_cap>blind_min,
                informed_strict=buyer_cap>informed_min)
def witness(horizon,fee,mode):
    success,cost,gross=route(horizon,mode)
    rows=[]
    for types in product((0,1),repeat=2):
        k=sum(types)
        outside=max(0,3*(9+k)-30)
        paid=k*success*fee
        # No positive gain for a low's incorrect direct upgrade; false physical claim cannot pass.
        low_gain=F(-33,16)*horizon-fee if mode=='choice' else -cost
        rows.append(dict(types=types,participating_high_net=str(gross-cost-success*fee),
            false_low_claim_net=str(low_gain),seller_margin=str(paid-outside),
            total_private_service_net=str(k*(gross-cost))))
    return rows
def public_pair(h):
    # Group fee: budget-balanced transfers occur only after both true types verified.
    # First inactivity ends attempts; expected cost includes only performed work.
    cost=COST*(1+P);gross=P**2*h*V
    return dict(horizon=h,checks=str(1+P),mixed_gain=str(gross-cost),
                # If operated before renewal with public sequential results,
                # first H alone at the boundary already moves the seller's optimum.
                first_high_quote_increment=str(3*F(21,2)-30))
if __name__=='__main__':
    print(json.dumps(dict(frontier=[bounds(t,m) for t in range(1,5) for m in ('choice','one_read')],
        contracts={'two_blind':witness(2,F(9,8),'choice'),'three_informed':witness(3,F(15,8),'choice'),
                   'four_verified':witness(4,F(5,2),'one_read')},
        pair=[public_pair(h) for h in range(1,5)]),indent=2))
