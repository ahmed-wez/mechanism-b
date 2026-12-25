"""Verify participation and the adverse tie against every permitted field plan."""
from commitment import F,MAPS,solve
import json
losses=(0,0,F(65,6),1,F(65,6))
v=solve((MAPS[0],),F(1,4),0,'both',losses=losses,detail=True)
assert v[2]==0
expected_loss=sum(x*y for x,y in zip(v[6:],losses))
right=11-expected_loss
founder=v[0]+right
audits=v[3]+v[2]
recipient=20*v[3]-right-audits
# Universal right if metered. A hidden actuator can fill every withheld order.
extra=4*(2-v[3])
print(json.dumps({k:str(x) for k,x in dict(expected_right=right,founder=founder,
    recipient=recipient,recipient_break_even_value=(right+audits)/v[3],
    maximum_extra_outside_continuation=founder-8,hidden_extra_receipts=extra).items()},indent=2))
