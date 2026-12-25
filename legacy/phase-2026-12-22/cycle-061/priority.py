"""Exact participation, displaced service, and conditional evidence at admission."""
from fractions import Fraction as F
from itertools import product
import json

p=F(1,16)
backup=F(61,64)
fee=F(1,128)

def cap(n,failed,dependent):
    # The contingent extra unit is independently supplied only at enrollment 20.
    return (9+int(n>=20) if dependent else 10) if failed else 23

def total(n,dependent):
    return sum(prob*min(n,cap(n,failed,dependent)) for failed,prob in ((True,p),(False,1-p)))

def main():
    rows=[]
    for j in range(11,21):
        share=total(j,False)/j
        marginal=total(j,False)-total(j-1,False)
        assert share>backup+fee and marginal<backup
        rows.append(dict(j=j,lottery=str(share),last_rank=str(marginal),fee=str(fee)))
    # Count the original holders, entrants and the loss at external providers.
    old_loss=10*(1-total(20,False)/20)
    new_gain=10*(total(20,False)/20-backup)
    assert new_gain-old_loss==10*(1-p-backup)
    worlds=[]
    for dep,backfill in product((False,True),(F(0),F(1,2))):
        delta=total(20,dep)-total(19,dep)
        net=delta-backup*(1-backfill)
        worlds.append(dict(extra_capacity=dep,backfill=str(backfill),
                           marginal_primary=str(delta),net_service=str(net)))
    # For an inference under stable term rules, missing the bad state in m
    # clean 19-applicant runs makes the two offered-capacity models identical.
    trials=next(m for m in range(100) if (1-p)**m<=F(1,20))
    return dict(offers=rows,old_loss=str(old_loss),new_gain=str(new_gain),
                collective_change=str(new_gain-old_loss),all_fees=str(10*fee),
                backfill_cutoff=str(1-(1-p)/backup),worlds=worlds,
                ordinary_trials_95_percent=trials,expected_rounds_to_bad=str(1/p))

if __name__=='__main__':print(json.dumps(main(),indent=2))
