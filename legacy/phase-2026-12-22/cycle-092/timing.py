"""Pay for a binding low tariff out of service receipts and an independently validated method."""
from fractions import Fraction as F
from itertools import product
import json
from close import P,V,COST
def run():
    p=P**2; attempt=COST*(1+P); calibration=F(1,4)+6*COST+F(1,8)
    buyer_value=5; standard_cost=4; price=F(15,4)
    ordinary_fee=F(5,8);lab_fee=F(3,4)
    private_mix=p*(price-calibration-lab_fee)-attempt
    assert private_mix>0 and price<min(buyer_value,standard_cost)
    rows={}
    for name,states in {'prior':[0,1,1,2],'mixed':[1],'no_mixed':[0,2],'known_HH':[2],
                        'one_known_high':[1,2]}.items():
        expected=lambda fn:sum((F(fn(k)) for k in states),F(0))/len(states)
        best_wait=expected(lambda k:max(0,3*(9+k)-30))
        fees=expected(lambda k:k*ordinary_fee+int(k==1)*p*lab_fee)
        rows[name]=dict(expected_high=str(expected(lambda k:k)),wait=str(best_wait),commissions=str(fees),margin=str(fees-best_wait))
    return dict(readiness_cost=str(attempt),active_run_cost=str(calibration),mixed_team_net=str(private_mix),
                unconditional_ordinary_gain=str(V-ordinary_fee),buyer_saving_vs_reference=str(standard_cost-price),
                reserve_per_attempt=str(2*COST+calibration),branches=rows)
if __name__=='__main__':print(json.dumps(run(),indent=2))
