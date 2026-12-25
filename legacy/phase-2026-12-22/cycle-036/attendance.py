"""Only the first completed backup call on an actual conflict is publicly observed."""
from fractions import Fraction as F
from pathlib import Path
import json

root=Path(__file__).resolve().parent
baseline=json.loads((root/'standby.json').read_text())
k,q,g=F(3,7),F(1,4),F(7,8)
out={}
for obj,row in baseline.items():
    delta=F(row['delta'])
    # Nonnegative payments, no bonds. All types can enroll and collect on a
    # spot call even when they do not sacrifice outside work to stay.
    cutoff=max(F(0),min(F(1),(delta-q/(g-q))/2))
    bonus=cutoff/(k*(g-q))
    access=q+(g-q)*cutoff
    payments=k*access*bonus
    gross=delta*cutoff
    assert gross-payments==(delta-q/(g-q))*cutoff-cutoff**2
    out[obj]=dict(effort_cutoff=str(cutoff),payment_on_call=str(bonus),
                  expected_bonus=str(payments),net_gain_over_spot=str(gross-payments))
(root/'attendance.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
