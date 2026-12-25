"""Check the closed-form selection rule on exchangeable priors and all named disclosures."""
from itertools import combinations,product
from math import comb
from fractions import Fraction as F
import json
from boundary import max_service
def validate(n,prior):
    probs={}; mass={}; val=F(0)
    for bits in product(range(2),repeat=n):
        k=sum(bits);j=min(k,n-k)
        w=prior[k]/comb(n,k)
        eligible=[i for i,b in enumerate(bits) if b]
        for record in combinations(eligible,j):
            p=w/comb(k,j)
            probs[record]=probs.get(record,0)+p
            mass[record]=mass.get(record,0)+p*k
            val+=p*j
    assert sum(probs.values())==1
    assert all(mass[r]==n*p/2 for r,p in probs.items())
    return val
def run():
    out=[]
    for n in (2,4,6,8,10):
        prior=[F(comb(n,k),2**n) for k in range(n+1)]
        v=validate(n,prior)
        assert v==F(max_service(n)['mean'])
        other=validate(n,[F(1,n+1)]*(n+1))
        out.append(dict(n=n,independent=str(v),uniform_count=str(other)))
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2))
