"""Exact two-day renewal with divisible first-day invoices and optional work."""
from fractions import Fraction as F
from itertools import product
import json

SERVICE=F(5,2)
INPUT=F(1,2)
FACE=F(13,4)
JOBS=('idle','spot','invoice')

def job(name,spot):
    # Input before urgent service, followed by immediate cash and/or invoice.
    if name=='invoice': return INPUT,F(0),FACE
    if name=='spot': return F(0),spot,F(0)
    return F(0),F(0),F(0)

def cycles(price,spot,face=FACE,allow_exit=False,vests=True):
    rows=[]
    for a,b in product(JOBS,repeat=2):
        u,ready,f=job(a,spot)
        v,late,h=job(b,spot)
        if f: f=face
        if h: h=face
        spend1=SERVICE+u
        spend2=SERVICE+v
        margin=ready+f+late+h-spend1-spend2
        # If workers quit before day two, only vested first-day receipts
        # can replenish the account by the next two-day boundary.
        if allow_exit:
            # A nonvesting claim is tested only with no sale/credit available.
            if not vests and price:
                raise ValueError("unpriced default risk")
            margin=min(margin,ready+(f if vests else 0)-spend1)
        if margin<0:continue
        sell=f if price==1 else min(f,margin/(1-price))
        reserve=max(spend1,spend1+spend2-ready-price*sell)
        rows.append((reserve,a,b,sell,margin-(1-price)*sell))
    return sorted(rows)

def feasible_step(B,price,spot,face=FACE):
    # Includes even one-off loss-making cycles. Among all that finish, retain
    # the largest available money. Selling the minimum needed is optimal.
    feasible=[]
    for a,b in product(JOBS,repeat=2):
        u,ready,f=job(a,spot)
        v,late,h=job(b,spot)
        f=face if f else f; h=face if h else h
        if B<SERVICE+u:continue
        short=max(F(0),2*SERVICE+u+v-B-ready)
        if short>price*f:continue
        sold=short/price if short else F(0)
        end=B-2*SERVICE-u-v+ready+late+f+h-(1-price)*sold
        feasible.append((end,a,b))
    return max(feasible,default=None)

def experiment():
    results=[]
    for price,spot in product((F(0),F(4,5),F(1)),(F(0),F(9,4),F(5,2))):
        r=cycles(price,spot)[0]
        assert feasible_step(r[0],price,spot)[0]>=r[0]
        B=r[0]-F(1,100)
        path=[]
        while (step:=feasible_step(B,price,spot)) is not None:
            assert step[0]<B
            B=step[0];path.append(str(B))
        results.append(dict(price=str(price),spot=str(spot),reserve=str(r[0]),jobs=r[1:3],
                            maximum_first_invoice_sale=str(r[3]),
                            exit_protected_reserve=str(cycles(price,spot,allow_exit=True)[0][0]),below_boundary_completed_cycles=len(path)))
    return results

if __name__=='__main__':
    values=experiment()
    assert not cycles(F(4,5),F(9,4),F(11,4))
    assert not cycles(F(0),F(9,4),allow_exit=True,vests=False)
    print(json.dumps(values,indent=2))
