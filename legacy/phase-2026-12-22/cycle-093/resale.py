"""Exact coalition deviation after the initial premium is sunk and before uses are known."""
from fractions import Fraction as F
from itertools import combinations
import json
people=frozenset(range(4))
states=[frozenset(c) for k in range(5) for c in combinations(people,k)]
safe=[s for s in states if len(s)>=3]
outside=F(17,2)
financed=stable=both=0
for mask in range(1<<len(safe)):
    rule=[s for i,s in enumerate(safe) if mask>>i&1]
    if any(s<t and t not in rule for s in rule for t in states): continue
    availability=sum((F(3,4)**len(s)*F(1,4)**(4-len(s)) for s in rule),F(0))
    required=outside-6*availability
    affordable=required<F(9,2)
    proof_of_failure=any(required>len(s)*F(9,8) for s in rule)
    financed+=affordable
    stable+=not proof_of_failure
    both+=affordable and not proof_of_failure
assert both==0
offer=F(5,4)
owner=outside-6*F(189,256)-3*offer
voter=offer-F(9,8)
assert min(owner,voter)>0
print(json.dumps(dict(financeable_rules=financed,
    rules_without_profitable_full_control_deviation=stable,
    passing_both=both, buyback_each=str(offer), owner_gain=str(owner),
    selling_voter_gain=str(voter), nonconsenting_voter_loss=str(F(9,8))),indent=2))
