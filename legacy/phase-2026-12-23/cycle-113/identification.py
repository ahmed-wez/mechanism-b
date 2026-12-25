"""Constructive two-experiment identification of prior strength and terminal weight in a specified family."""
from fractions import Fraction as F
from itertools import product
import json

def slope(n,k,w):return F(n,1)/((n+k)*(1+w))
def identify(n1,b1,n2,b2):
    line=(1/b1-1/b2)/(F(1,n1)-F(1,n2))
    intercept=1/b1-line/n1
    return line/intercept,intercept-1

def run():
    pars=list(product((F(0),F(1),F(2),F(4)),(F(0),F(1,2),F(1),F(2))))
    for k,w in pars:assert identify(2,slope(2,k,w),8,slope(8,k,w))==(k,w)
    # Same response to any evidence mean at n=2; different at n=8.
    pair=[(F(4),F(0)),(F(1),F(1))]
    return dict(checked=len(pars),comparison=[dict(k=k,w=w,at_two=slope(2,k,w),
              at_eight=slope(8,k,w)) for k,w in pair],
              only_two_count=len({slope(2,k,w) for k,w in pars}))
if __name__=='__main__':print(json.dumps(run(),indent=2,default=str))
