"""Quarter-unit ledger. Each modeled job also serves one committed site."""
from fractions import Fraction as F
import json
SERVICE, MATERIAL, FACE = 10, 2, 13

def clear(cash,n,x,paid):
    assert 0<=paid<=x<=n and cash>=SERVICE*n+MATERIAL*x
    return cash-SERVICE*n-MATERIAL*x+SERVICE*(n-x)+FACE*paid

def robust(cash,incumbent):
    assert SERVICE*incumbent<=cash
    n=max(incumbent,cash//22)
    x=min(n,(cash-SERVICE*n)//12)
    assert clear(cash,n,x,0)>=SERVICE*n
    return n,x

def main():
    for cash in range(22,441):
        for old in range(cash//10+1):
            n,x=robust(cash,old)
            # Floor rounding may leave one more admissible site at this x.
            assert all(y<=x for m in range(old,cash//10+1)
                       for y in (min(m,(cash-10*m)//12),))
    cash=220
    path=[];prior=0
    for t in range(61):
        n,x=robust(cash,prior)
        short=clear(cash,n,x,0)
        assert clear(short,n,0,0)==short
        if t in (0,10,30,60):
            path.append(dict(t=t,cash=cash/4,admitted=n,invoices=x,
                             default_cash=short/4,spot_reserve=SERVICE*n/4))
        cash=clear(cash,n,x,x);prior=n
    # A copied limit can be exceeded even though both books individually pass.
    B=220;n=16;x=5
    one=clear(B,n,x,0);two=clear(B,n,2*x,0)
    assert one>=SERVICE*n>two
    # Allow blocks of thirteen with j independently guaranteed payments.
    floors=[]
    for j in range(14):
        current=(SERVICE+MATERIAL)*13
        next_floor=SERVICE*13
        initial=max(current,current+next_floor-FACE*j)
        assert initial-current+FACE*j>=next_floor
        if initial>current:assert initial-1-current+FACE*j<next_floor
        floors.append(dict(guaranteed=j,start=initial/4,good_growth=str(1+F(13,initial))))
    premium=F(5,46)
    assert (F(1,4)-premium)/(3+premium)==F(1,22)
    return dict(floors=floors,break_even_fee=str(premium),path=path,robust_growth_ceiling=str(F(23,22)),vested_growth_ceiling=str(F(13,12)),
                two_books=dict(start=B/4,sites=n,each_invoices=x,one_default=one/4,
                               combined_default=two/4,required=SERVICE*n/4))

if __name__=='__main__':print(json.dumps(main(),indent=2))
