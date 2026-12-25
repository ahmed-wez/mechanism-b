"""Minimax public assignment, including randomization among admissible priority rules."""
import json
from fractions import Fraction as F
from itertools import combinations
from residual import worst
from stock import N,binomial

def optimize(r,linked=False):
    outside=sum(p*max(0,3*i-2*N) for i,p in binomial(N,F(1,2)))
    if linked:
        from matched import premium_record
        outside=F(0)
    records=[]; cuts={F(0),F(1)}
    for k,p in binomial(N,F(3,8)):
        choices=[]
        for j in range(max(0,r+k-N),min(r,k)+1):
            d=[(k-j+i,w) for i,w in binomial(N-k-(r-j),F(1,5))]
            h=sum(i*w for i,w in d)
            rent=-premium_record(k,r,j) if linked else max(0,3*h-2*(N-r))
            choices.append((worst(d,N-r,F(0)),rent,j))
        for (a,b,_),(c,e,_) in combinations(choices,2):
            if b!=e and 0<(v:=(a-c)/(b-e))<1:cuts.add(v)
        records.append((p,choices))
    def dual(lam):
        return lam*outside+sum(p*min(a-lam*b for a,b,_ in choices) for p,choices in records)
    score,lam=max((dual(z),z) for z in cuts)
    # Construct a matching assignment from the two extremal minimizing branches.
    arms=[]
    for direction in [-1,1]:
        L=R=F(0);rule=[]
        for p,choices in records:
            a,b,j=min(choices,key=lambda v:(v[0]-lam*v[1],direction*v[1]))
            L+=p*a;R+=p*b;rule.append(j)
        arms.append((L,R,rule))
    (a,b,high),(c,e,low)=arms
    frac=F(0) if b==e else max(F(0),min(F(1),(outside-e)/(b-e)))
    L=frac*a+(1-frac)*c;R=frac*b+(1-frac)*e
    premium=max(0,outside-R)
    assert score==L+premium
    return dict(r=r,net=str(F(15,32)-score),loss=str(L),premium=str(premium),
                lambda_dual=str(lam),weight=str(frac),high_rent_rule=high,low_rent_rule=low)
if __name__=='__main__':print(json.dumps([optimize(r) for r in range(16)],indent=2))
