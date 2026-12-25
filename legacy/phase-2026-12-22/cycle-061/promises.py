"""Service duration, local recruitment and the cost of splitting authority."""
from fractions import Fraction as F
from itertools import product
import json

def complete(K,n,x,g):
    return 0<=g<=n and 0<=x<=n and 10*n+2*x<=K and 10*g+12*x<=K

def main():
    sizes=[]
    for theta in (F(0),F(1,4),F(1,2),F(3,4),F(1)):
        x=4
        g=int(x*theta)
        K=12*x+10*g
        assert complete(K,x,x,g) and not complete(K-1,x,x,g)
        sizes.append(dict(permanent_share=str(theta),clean_multiplier=str(1+F(x,K))))
    for K in range(15,160):
        for x,g in product(range(10),repeat=2):
            if complete(K,g,x,g):
                n=(K-2*x)//10
                assert complete(K,n,x,g)
    # Each disconnected desk sees only its own applicants before the deadline.
    best=[]
    for a,b in product(range(11),repeat=2):
        if a+b<=10:best.append((min(a,b),a,b))
    assert max(best)==(5,5,5)
    return dict(shares=sizes,disconnected_worst_concentration=max(best),
                mixed_example=dict(cash=55,guaranteed=10,invoices=10,total_now=20,
                                   short_default_cash=25,clean_cash=57.5))
if __name__=='__main__':print(json.dumps(main(),indent=2))
