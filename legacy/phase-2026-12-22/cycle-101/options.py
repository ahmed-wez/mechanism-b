"""A prefunded second route, with a public trial register and recipient control of dispatch."""
import sys,json
from pathlib import Path
from fractions import Fraction as F
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-100'))
from menu import technology
from commission import H,cost,values
from founder import study

def mean(xs):return sum(xs,F(0))/len(xs)
def run():
    main=[technology(v,H,cost)[0] for v in values]
    virtual=[v-F(7-i,8) for i,v in enumerate(values)]
    baseline=study(virtual)
    M=F(baseline['owner']);B=F(baseline['buyer']);S=mean(main)
    gross=S-M-B
    # Substitutes other than the rival can exist before entry. Here the monopoly
    # benchmark uses no trade as the buyer's reservation utility.
    result={}
    for h in range(7):
        fallback=[technology(v,h,cost)[0] for v in values]
        result[h]=dict(guaranteed_recipient=str(mean(fallback)),
                       incumbent_profit_ceiling=str(mean([a-b for a,b in zip(main,fallback)])),
                       max_customer_subscription=str(mean(fallback)-B))
    fee=F(1,100)
    V=mean([max(0,v-fee) for v in main])
    rent=S-V  # Seven participating types, the low type efficiently abstains.
    setup=F(1,50);license=F(11,100);sub=F(27,200)
    # Founder owns the bottleneck but can irrevocably convey fallback capacity before type.
    # Fallback toll paid only on actual use. Incumbent matches and wins ties.
    gains=(license+rent-M,V-sub-B,sub-license-setup)
    assert min(gains)>0
    return dict(monopoly_founder=str(M),monopoly_recipient=str(B),efficient_surplus=str(S),
                replacement_gain=str(gross),discipline=result,toll=str(fee),
                incumbent_matched_profit=str(rent),recipient_before_subscription=str(V),
                transfer=dict(setup=str(setup),license=str(license),subscription=str(sub),
                              founder_gain=str(gains[0]),recipient_gain=str(gains[1]),entrant_gain=str(gains[2])),
                entrant_route_uses=0)
if __name__=='__main__':print(json.dumps(run(),indent=2))
