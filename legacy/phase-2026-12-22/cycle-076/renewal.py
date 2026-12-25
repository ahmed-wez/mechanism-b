"""Test incidence of calibration cost and private incentives when acquired methods travel."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
from discovery import acquire,observe,pairings
def shared():
    all_h=tuple(pairings(tuple(range(4))))
    rows=[]
    for actual in all_h:
        method,history=acquire(actual)
        for claimed in (1,2,3):
            verified=observe(actual,(claimed,),0)==-1
            assert verified==(claimed==method[1])
        # One commissioned pair is now used on 12 beneficiaries' different loads.
        hits=0
        for site in range(12):
            total=5+site;bins=[0]*4
            for ix,(a,b) in enumerate(actual):
                bins[a]=(3*ix+site)%total;bins[b]=total-bins[a]
            hits+=2*(bins[0]+bins[method[1]])==sum(bins)
        rows.append(dict(wiring=actual,calibrations=len(history),served=hits))
    return rows
def run():
    prices=json.loads(Path(__file__).with_name('financing.json').read_text())
    loss=F(361,729);profit=F(prices['posted_profit']);risk=F(1,2187)
    z=F(3,4)
    return dict(shared_commissioning=shared(),independent_drift_floor_at_12=12*F(9001,18000),
                weight_on_buyer_net_to_prefer_free_teaching=profit/loss,
                weight_on_avoided_routing_loss_alone=profit/(12*risk),
                prior_hint_accuracy=z,verification_and_repair_cost=1-z/2,
                independent_rebuild_cost=F(5,6),max_fee_on_verified_success=(F(5,6)-(1-z/2))/z)
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
