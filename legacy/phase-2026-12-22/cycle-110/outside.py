"""Check the exact transfer needed when selective disclosure remains possible."""
from bargaining import run,F
import json

def check():
    rows=[]
    for exp in run():
        s=exp['outcomes'];p=s['commit'];v=s['veto'];sale=s['sale']
        loss=p['exposures']
        assert p['cash']==v['cash']+loss
        assert v['recipient']==p['recipient']+4*loss
        raw_payment=p['recipient']-sale['recipient']
        assert raw_payment==4*(sale['exposures']-loss)
        rows.append(dict(price=exp['price'],segment=exp['segment'],veto_minimum_receipt=loss,
                    recipient_value_of_veto=4*loss,raw_buyout_to_match_selective_disclosure=raw_payment,
                    buyout_founder_cash=sale['cash']-raw_payment))
    return rows
if __name__=='__main__':print(json.dumps(check(),indent=2,default=str))
