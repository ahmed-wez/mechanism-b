"""Prepaid revision option. Check all unilateral quote/exercise deviations and liquidity."""
from fractions import Fraction as F
from adaptive import plans,worlds,costs
import json

def run():
    hull=plans(worlds,0,False)
    price=(F(33,16),F(35,16))
    fee=F(21,16)
    deposit=max(costs)-price[1]+F(1,16)
    records=[]
    for k in costs:
        quotes=[]
        for p in price:
            ranked=sorted(hull,key=lambda b:b.net-p*b.sales,reverse=True)
            b=ranked[0]
            assert b.net-p*b.sales>ranked[1].net-p*ranked[1].sales
            # A wrongly selected low quote could profit by default only if its shortfall
            # exceeds the escrow. Allow default on delivery when evaluating this deviation.
            cash=b.sales*max(p-k,-deposit)
            quotes.append((cash,p,b))
        quotes.sort(key=lambda r:r[0],reverse=True)
        cash,p,b=quotes[0]
        assert cash>quotes[1][0] and p+deposit>k
        assert b.net-k*b.sales==max(a.net-k*a.sales for a in hull)
        records.append(dict(k=k,price=p,sales=b.sales,buyer=b.net-p*b.sales-fee,
                            founder=fee+cash,alternative_margin=quotes[1][0],
                            delivered_margin=p-k,default_margin=-deposit))
    buyer=sum(r['buyer'] for r in records)/4
    seller=sum(r['founder'] for r in records)/4
    return dict(rows=records,buyer=buyer,founder=seller,increment_vs_spot=seller-F(23,16),
                deposit=deposit,fee=fee,total=buyer+seller,
                largest_carry_rate_to_beat_spot=(seller-F(23,16))/deposit,
                buyer_working_cash_bound=fee+max(price)+F(5,8))
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
