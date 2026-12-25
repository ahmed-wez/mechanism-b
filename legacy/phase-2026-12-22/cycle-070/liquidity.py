"""Exact two-shift outside options, in sixteenths, with spot sales and chronological cash."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
# One small press. Before work, an independent dealer sells up to four raw units
# per shift at 6 ticks each. A spot buyer pays 4 per unit after work.
# Demand is public before orders, one fair A/B request each shift.
@lru_cache(None)
def value(t,a,b,cash,owed=-1,debt=0):
    if not t:
        if owed>=0 and (a,b)[owed]<1:return None
        net=cash+4*(a+b-int(owed>=0))-debt
        return F(net) if net>=0 else None
    total=F(0)
    for d in (0,1):
        top=None
        for x in range(min(4,cash//6)+1):
            for y in range(min(4-x,(cash-6*x)//6)+1):
                stock=(a+x,b+y);money=cash-6*(x+y)
                # One operator can take the independent wage instead of both service and production.
                events=[(stock,money+4)]
                for serve in range(1+int(stock[d]>0)):
                    s=list(stock);s[d]-=serve
                    events.append((s,money+12*serve))
                    for act in (0,1):
                        if s[1-act]:
                            z=s.copy();z[1-act]-=1;z[act]+=2
                            events.append((z,money+12*serve))
                for z,m in events:
                    for keep_a in range(z[0]+1):
                        for keep_b in range(z[1]+1):
                            income=4*(sum(z)-keep_a-keep_b)
                            v=value(t-1,keep_a,keep_b,m+income,owed,debt)
                            if v is not None and (top is None or v>top):top=v
        if top is None:return None
        total+=top/2
    return total
def run():
    plain=value(2,0,0,2)
    loan=value(2,0,1,2,1)
    rent=5;W=2;working=[]
    for _ in range(2):
        W+=12-rent;working.append(W)
    assert W==16
    disc=F(4,5)
    founder=disc*F(rent,16)+disc**2*(1+F(rent,16))
    amended=F(17,64)
    W2=F(1,8)+2*(F(3,4)-amended)
    premium=disc*amended+disc**2*(1+amended)
    credit=value(2,0,0,12,debt=10)/16
    return dict(amended_rent=str(amended),amended_wealth=str(W2),amended_founder_pv=str(premium),
                outside_with_zero_interest_credit=str(credit),outside_final=str(plain/16),free_seed_loan_final=str(loan/16),
                lease_final_before_purchase=list(map(lambda x:str(F(x,16)),working)),
                lease_final_wealth='1',founder_present=str(founder),
                liquidation='1',direct_replication_wage_threshold=str(F(12-rent,16)))
if __name__=='__main__':print(json.dumps(run(),indent=2))
