"""Invasion under hidden type, and institutional continuity needed to price the exit option."""
import json
from fractions import Fraction as F
from screening import run
from options import run as compare
def experiment():
    s=run();opt=compare();price=F(16)
    gain=opt['max_refusal_gain']
    safe_margin=price-s['aligned'][0];mimic_margin=price-s['cash_imitation'][0]
    assert mimic_margin-safe_margin==gain
    threshold=gain/(gain+safe_margin)
    # One unconsented stop forgoes access next cohort with probability r. Good
    # standing returns with probability 1-r at each successive boundary.
    trials=[]
    for delta,r in ((F(19,20),F(1)),(F(19,20),F(99,100)),(F(99,100),F(99,100))):
        eff=delta*r
        trials.append(dict(discount=delta,recognition=r,loss=eff*safe_margin/(1-eff),
                           deters=eff*safe_margin/(1-eff)>=gain))
    pop=[]
    for initial in (F(1,4),F(3,4)):
        x=initial
        for step in range(512):
            if x<s['max_threshold']:break
            # One unit of inherited standing productive capital plus all profits
            # is used as reproductive weight. Infinite deterministic population.
            new=x*(1+safe_margin)/(x*(1+safe_margin)+(1-x)*(1+mimic_margin))
            assert new<x;x=new
        pop.append(dict(initial=initial,turns_before_refusal=step,share_at_refusal=x))
    return dict(safe_margin=safe_margin,mimic_margin=mimic_margin,
                threshold_discount_times_recognition=threshold,cases=trials,
                excluded_margin_with_paid_access=price-opt['optimal_paid_cost'],populations=pop)
if __name__=='__main__':print(json.dumps(experiment(),indent=2,default=str))
