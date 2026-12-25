"""Synthesize a coarsened experimental readout and audit ordinary-history equivalence."""
from math import comb
from fractions import Fraction as F
from pathlib import Path
import json
def beta(a,b):
    return F(1,(a+b-1)*comb(a+b-2,a-1))
def term(m,k):
    # Integral of p (3p-2)(2p-1) times Pr(K=k|p) under the uniform prior.
    a,b=k+2,m-k+1
    return comb(m,k)*(6*beta(a+2,b)-7*beta(a+1,b)+2*beta(a,b))
def scan(m):
    terms=[term(m,k) for k in range(m+1)]
    g=[k for k,x in enumerate(terms) if x<0]
    return g,-sum((terms[k] for k in g),F(0))
rows=[]
for m in range(201):
    g,margin=scan(m)
    if g:rows.append((margin/(m+2),m,g,margin))
first=rows[0]
best=max(rows)
print('first',first[1],first[2],str(first[3]),float(first[3]))
print('best margin per reserved draw through 200',best[1],best[2],float(best[3]),float(best[0]))
for _,m,g,margin in [first,best]:
    extra=sum(comb(m,k)*(2*beta(k+3,m-k+1)-beta(k+2,m-k+1)) for k in g)
    for sgn in (1,-1):
        mass=(F(1,2)+sgn*extra)/2
        gain=-sgn*margin/(2*mass)
        print(m,sgn,'probability',float(mass),'conditional protective advantage of approval',float(gain))
for s in range(65):
    for f in range(65-s):
        protect=(s+1)>2*(f+1)
        private=F(1,10)*F(2)**(s-2*f)>F(1,5)
        assert protect==private
path=Path(__file__).resolve().parent/'diagnostic.json'
path.write_text(json.dumps(dict(n=first[1],counts=first[2],baseline='one positive observation'),indent=2)+'\n')
