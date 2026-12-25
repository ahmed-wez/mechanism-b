"""Exact largest undetectable faithful-fraction change for k joint probes."""
from fractions import Fraction as F
from itertools import combinations
from math import prod,comb
import json

def sharp(n,k):
    if k==n:
        return F(0),[],[]
    best=F(-1)
    for rest in combinations(range(1,n+1),k+1):
        support=(0,)+rest
        w=[F(1,prod(s-t for t in support if t!=s)) for s in support]
        delta=[v/sum(x for x in w if x*w[0]>0) for v in w]
        if delta[0]>best:
            best=delta[0]
            plus=[F(0)]*(n+1)
            minus=plus.copy()
            for d,v in zip(support,delta):
                plus[d]=max(0,v)
                minus[d]=max(0,-v)
    assert sum(plus)==sum(minus)==1
    for j in range(k+1):
        assert sum((x-y)*comb(i,j) for i,(x,y) in enumerate(zip(plus,minus)))==0
    return best,plus,minus

if __name__=='__main__':
    out={}
    for n in (4,8):
        out[n]=[{'k':k,'gap':str(g),'positive':list(map(str,a)),'negative':list(map(str,b))}
                for k in range(n+1) for g,a,b in [sharp(n,k)]]
    print(json.dumps(out,indent=2))
