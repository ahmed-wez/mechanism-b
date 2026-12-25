"""Can the founder manufacture an outcome claim without a public success meter?"""
from fractions import Fraction as F
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
n=96;stake=F(5,4);price=F(1,2)
def deliver(local_orientation,report,first_possession):
    # One of two keyed production lines accepts the local work order. Useful
    # material enters preassigned bins. No settlement reads a quality label.
    pieces=96 if local_orientation==report else 0  # quarters of stock
    if first_possession:
        owner_pieces=min(5,pieces)
    else:
        # After input has been disclosed, the private owner takes the full lot.
        owner_pieces=0
    return F(pieces-owner_pieces,4),F(owner_pieces,4)
def witness(owner,wrong):
    report=0 if not wrong else 1
    founder,provider=deliver(0,report,owner)
    harm=int(report==0)
    return founder,provider-harm
def upper(alpha):
    # Engineering cost alpha times the achievable payment difference if claims
    # are substituted for pilot work. Other parameters match T2-024.
    rate=min(F(10),alpha)
    slope=F(14)-rate
    return max(F(6),slope*F(1,2)-1,slope*n-1)
if __name__=='__main__':
    assert witness(True,False)[1]-witness(True,True)[1]==F(1,4)
    assert witness(False,False)[1]<witness(False,True)[1]
    # All bins installed and one persistent copy acquired before any revenue.
    supply=64
    minimum=supply-n*price-1
    assert minimum>=0
    open_gain=n*(24-stake+2-price-12)-1
    protected_upper=n*12  # even free, perfectly accurate protected service, no copy
    assert open_gain>protected_upper
    out=dict(open_gain=str(open_gain),protected_upper=str(protected_upper),
             minimum_lead=str(open_gain-protected_upper),minimum_cash=str(minimum),
             worker_surplus=str(n*(stake-1)),side_work=n,
             alpha_for_repaired_witness_to_beat_upper=str(F(14)-F(413,96)),
             bounds={str(alpha):str(upper(alpha)) for alpha in (F(1,2),F(9),F(10))})
    (ROOT/'output.json').write_text(json.dumps(out,indent=2));print(out)
