"""Risk-neutral competitive title resale and delayed assignment of ordinary vs callable rights."""
from fractions import Fraction as F
import json
from pathlib import Path
rows=json.loads(Path(__file__).with_name('titles.json').read_text())
open_row=next(x for x in rows if x['mode']=='unpriced inquiry')
open_cash=F(open_row['operation'])
open_loss=-F(open_row['recipient'])/4
install=F(1,8)
# Current user can post a physically deliverable voluntary tender for 1/16.
# Fee grid in sixteenths; accept on exact indifference.
def optimum(cap):
    best=None
    tested=[]
    for offer_ticks in range(34):
        offer=F(offer_ticks,16)
        low=offer>=F(5,16);high=offer>=F(33,16)
        count=(int(low)+int(high))*2
        cash=count*(F(3,4)-offer)
        utility=2*sum((max(0,offer-F(1,16)-v) for v in (F(1,4),F(2))),F(0))
        # Post-success trades can be declined by the purchaser; prices above
        # buyer value are only a committed subsidy and cannot increase total surplus.
        kink=(3+utility/4-cap)/(open_loss+utility/4)
        for f in {F(0),F(1),F(min(1,max(0,kink)))}:
            premium=4*min(cap,3-f*open_loss+(1-f)*utility/4)
            private=premium+f*open_cash+(1-f)*cash-(install if f<1 else 0)
            assert isinstance(private,F)
            tested.append((private,-f, -offer,f,premium))
    best=max(tested)
    return dict(cap=str(cap),founder=str(best[0]),fraction_open=str(best[3]),
                winner_offer=str(-best[2]) if best[3]<1 else None,
                title_receipts=str(best[4]),unconsented=str(4*best[3]),
                fully_open=str(4*min(cap,3-open_loss)+open_cash),
                protected=str(4*min(cap,3)+F(3,4)))
if __name__=='__main__':print(json.dumps([optimum(c) for c in (F(15,8),F(2),F(5,2),F(3))],indent=2))
