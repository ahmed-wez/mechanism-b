"""Bound the value of an eligible causal test under two meanings of joint safety."""
from fractions import Fraction as F
from allocation import solve
import json
def run():
    penalty=4096
    learned=solve('linked',penalty,transfer=True)
    regular=solve('independent',penalty)
    mixture=solve('mixture',penalty)
    cc,ci=learned['linked'],learned['independent']
    assert cc['contradiction']==0 and ci['contradiction']>0
    prior_i=F(1,2)
    premium=mixture['objective']-(cc['loss']+regular['objective'])/2
    # At a contradiction the next independent round starts under the correct policy.
    lifetime=prior_i*(ci['loss']-regular['objective'])/ci['contradiction']
    test_fee=F(5,2)
    assert lifetime<test_fee
    hard={r:solve(r,penalty,hard=True) for r in ('linked','independent','linked_unproven','mixture')}
    gap=hard['linked_unproven']['objective']-hard['linked']['objective']
    horizon=int(test_fee//(gap/2))+1
    return dict(ordinary=dict(oracle_link=cc['loss'],oracle_independent=regular['objective'],
                     uncertain_one_wave=mixture['objective'],one_wave_perfect_info=premium,
                     contradiction_if_independent=ci['contradiction'],using_linked_policy_if_independent=ci['loss'],
                     lifetime_value_upper=lifetime,upfront_test=test_fee,
                     population_double_loss_at_identifying_wave=ci['double']/ci['contradiction']),
                zero_simultaneous_errors=dict(per_wave=hard,linked_penalty_of_unproven_regime=gap,
                     ex_ante_per_wave_lower=gap/2,sufficient_horizon=horizon,
                     guaranteed_net_at_threshold=horizon*gap/2-test_fee))
if __name__=='__main__':print(json.dumps(run(),default=str,indent=2))
