"""Late collective upgrade before use values are learned, with real payment costs."""
from fractions import Fraction as F
import json
def run(cap,processing):
    # One cooperative holds the four titles after the capped resale. Members
    # share costs equally. Default is open survey. Rights under upgrade follow use.
    # One upgrade fee and the processing cost are borne before values are drawn.
    baseline=F(15,8)
    # At the largest acceptable price, upgrading vs open is a weak best response.
    # A second candidate uses minimum fee to attain the resale cap.
    candidates={F(0),4*(3-baseline)-processing,max(F(0),4*(3-cap)-processing)}
    rows=[]
    for fee in candidates:
        if fee+processing>4*(3-baseline):continue
        price=min(cap,3-(fee+processing)/4)
        rows.append((4*price+fee+F(3,4),-fee,price))
    private,negfee,price=max(rows)
    return dict(cap=str(cap),cost=str(processing),founder=str(private),fee=str(-negfee),title_price=str(price),
                strict_take=(-negfee+processing<4*(3-baseline)))
if __name__=='__main__':
    print(json.dumps([run(cap,cost) for cap in (F(15,8),F(2),F(5,2),F(3))
                      for cost in (F(1,16),F(1,4))],indent=2))
