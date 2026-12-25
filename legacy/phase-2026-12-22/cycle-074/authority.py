"""Price the right to switch offers; allow the primary operator to implement an equivalent quote."""
from fractions import Fraction as F
from port import run
from last_move import run as regular
import json
def study():
    d=F(7,16);rows=[]
    for toll in (F(1,64),F(1,16)):
        for w in (0,F(1,4),1):
            r=run(d,w,bond=toll)
            rows.append(dict(toll=toll,weight=w,**r))
    # Equivalence construction: replay a zero-toll, balanced cash protocol.
    # Replace its planned ports by identical in-place final offers and identical refunds.
    # All previously available unplanned ports still exist and now incur the toll.
    neutral=run(d,0)
    assert neutral['cash']==F(17,8) and neutral['missed']==0
    thin=regular(d,0,pool=True,deposit=2,minimum=0,maximum=8)
    return dict(toll_rows=rows,compiled_cash=neutral,one_price_low_liquidity=thin,
                all_quotes_no_planned_switch={str(l):regular(d,l,reprice=True)['status'] for l in (0,F(1,4),1)})
if __name__=='__main__':print(json.dumps(study(),indent=2,default=str))
