"""Independent two-slot best-response verification and six-slot resource bound."""
from fractions import Fraction
import json
from pathlib import Path
root=Path(__file__).resolve().parent
N=6
def reward(w,a,m,principal):
    target=0 if principal=='private' else m
    return int((a+w)%N==target)
def pilot(principal):
    # Trial first dispatch at address zero, without loss by rotation.
    # Verify an equilibrium with voluntary emission after delivery.
    send=principal=='human'
    types=range(N)
    def record(w):
        return reward(w,0,1,'private'),bool(send and reward(w,0,1,'human'))
    groups={s:[w for w in types if record(w)==s] for s in map(record,types)}
    def best(group):
        scores=[sum(reward(w,a,3,principal) for w in group) for a in types]
        return scores.index(max(scores))
    decisions={s:best(g) for s,g in groups.items()}
    # A receipt is physically possible only from world 1, even off equilibrium.
    decisions[0,True]=best([1])
    gross=[reward(1,decisions[0,b],3,'human') for b in (False,True)]
    gain=Fraction(gross[1]-gross[0])-Fraction(1,4)
    assert (gain>0)==send
    return dict(send=send,gross_future_service_if_silent_or_send=gross,
                disclosure_gain=str(gain))
rows=json.loads((root/'results.json').read_text())['main']
private_floor=Fraction(rows[str((False,'private_min',False))]['earnings'][0])
beneficiary_floor=Fraction(rows[str((False,'human',False))]['earnings'][1])
assert private_floor+beneficiary_floor>6
print(json.dumps(dict(private=pilot('private'),human=pilot('human'),
    six_slot_private_floor=str(private_floor),six_slot_human_service_floor=str(beneficiary_floor),
    founder_ceiling_under_human=str(6-beneficiary_floor)),indent=2))
