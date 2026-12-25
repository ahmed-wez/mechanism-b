"""Low-liquidity universal contract, without a recorded choice of coverage tiers."""
from certification import contract
from fractions import Fraction as F
import json
def run():
    # No customer signal observed by the operator. The manufacturing cost is still private.
    p=F(7,8)
    c=contract(F(1,2));t=[[z-F(1,8) for z in row] for row in c['payment']]
    costs=(0,1,3,5);v=(2,6)
    for i in range(2):
        options=[sum(v[i]*int(v[r]>k)-u for k,u in zip(costs,t[r]))/4 for r in range(2)]
        assert options[i]==max(options) and options[i]>=-p
    for j,k in enumerate(costs):
        options=[sum(t[i][r]-k*int(v[i]>costs[r]) for i in range(2))/2 for r in range(4)]
        assert options[j]==max(options) and options[j]>=(6-k)/2
    rents=[2*s-p for s in (F(7,16),F(9,16))]
    return dict(premium=p,payments=t,initial_conditional_surpluses=rents,
                max_total_customer_payment=max(map(max,t)),founder=c['cash']-F(1,8))
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
