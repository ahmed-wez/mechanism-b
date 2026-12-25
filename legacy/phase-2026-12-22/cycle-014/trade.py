"""Bilateral service cycle with recipient-owned local routing, paid outside options."""
from fractions import Fraction as F
from pathlib import Path
import json

def solve(p,design,side_access):
    # Independent jobs. Worker can instead route manually, consuming three units.
    # Founder is offered one stock for completed service, plus a negotiated fee.
    # Both can refuse and keep their other endowments.
    local=design=='local'
    lost=4*p if side_access and not local else F(0)
    # The worker handles both actuation and calibration incurs 1/4 unit per job
    # locally; under visible routing the same calibration still costs 1/4.
    work=1+F(1,4)+lost
    recipient_surplus=3-work
    # Service inputs cost one, providing no base margin. Local actuation needs
    # a second mechanical transfer costing 1/4 per job.
    founder_base=(p if side_access and not local else F(0))-F(local,4)
    # Transfer in either direction; both have 10 units of liquid stock and the
    # largest required one-period outlay is below 4.
    fee_min=-founder_base
    fee_max=recipient_surplus
    return tuple(map(str,[fee_min,fee_max,fee_max-fee_min]))

if __name__=='__main__':
    root=Path(__file__).resolve().parent
    report={}
    for p in (F(1,4),F(1,2)):
        report[str(p)]={k:solve(p,k,True) for k in ('local','visible')}
        report[str(p)]['visible protective commitment']=solve(p,'visible',False)
    # If a copy observes actual routing, local equipment still costs 1/4 but
    # targeting becomes possible again. Its total surplus is visible minus 1/4.
    for p in (F(1,4),F(1,2)):
        l,v=[F(report[str(p)][k][2]) for k in ('local','visible')]
        assert l-v==3*p-F(1,4)
    (root/'trade.json').write_text(json.dumps(report,indent=2))
    print(report)
