"""Enumerate all winning coalitions of four independent holders of physical access rights."""
from itertools import combinations
from fractions import Fraction as F
import json

people = frozenset(range(4))
coalitions = [frozenset(c) for k in range(5) for c in combinations(people,k)]
available = {s:F(3,4)**len(s)*F(1,4)**(4-len(s)) for s in coalitions}
assert sum(available.values())==1
def repurchase_loss(consent, exempt):
    return 3*len(consent-{exempt})
def best_rule(possible_exempt):
    safe = {s for s in coalitions if all(repurchase_loss(s,e)>5 for e in possible_exempt)}
    # Audit every possible Boolean rule, including asymmetric ones. A monotone rule
    # remains operable when additional participants become available.
    best=F(-1)
    winners=0
    for mask in range(1<<len(coalitions)):
        chosen={s for i,s in enumerate(coalitions) if mask>>i&1}
        if not chosen<=safe or any(a<b and b not in chosen for a in chosen for b in coalitions):
            continue
        value=sum((available[s] for s in chosen),F(0))
        if value>best: best,winners=value,1
        elif value==best: winners+=1
    assert winners==1 and best==sum(available[s] for s in safe)
    return best, safe
blind, blind_rule=best_rule(people)
mapped, mapped_rule=best_rule({0})
assert blind_rule=={s for s in coalitions if len(s)>=3}
assert mapped_rule=={s for s in coalitions if len(s-{0})>=2}
fee_each=F(17,16)
owner_outside=F(12+5,2)
owner_gain=4*fee_each+6*blind-owner_outside
voter_gain=F(9,8)-fee_each
assert min(owner_gain,voter_gain)>0
# A wrong exemption makes pairs (true exempt, one exposed) affordable.
witness=next(sorted(s) for s in coalitions if s in mapped_rule and repurchase_loss(s,1)<5)
# Re-run minimal winning coalitions under changed gains and one extra independent path.
def min_capture(rule, possible):
    return min(repurchase_loss(s,e) for s in rule for e in possible)
print(json.dumps(dict(blind_service=str(blind), mapped_service=str(mapped),
    information_value_before_cost=str(6*(mapped-blind)),
    min_capture_blind=min_capture(blind_rule,people), min_capture_unanimous=min_capture({people},people),
    wrong_map_witness=witness, wrong_map_loss=repurchase_loss(frozenset(witness),1),
    bypass_capture=min_capture(blind_rule|{frozenset()},people), owner_outside=str(owner_outside),
    owner_increment=str(owner_gain), individual_increment=str(voter_gain),
    max_upfront_funding=str(4*F(9,8)), necessary_blind_premium=str(owner_outside-6*blind)),indent=2))
