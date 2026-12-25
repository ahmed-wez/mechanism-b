"""Second Bellman calculation on raw likelihood vectors with all oriented probes."""
from functools import lru_cache
from fractions import Fraction
from itertools import product
from math import gcd
from functools import reduce
import json
vec=tuple(product(range(2),range(4)))
front=[tuple(map(Fraction,a)) for a in json.load(open('frontier.json'))]
def bound(w):
    @lru_cache(None)
    def search(g,t,left):
        mass=sum(g);stop=0
        for panel in range(1,15):
            opt=[]
            for a in range(2):
                opt.append(sum(v*(int(((panel>>j)&1)==a)+w*int((((panel>>j)&1)^k)==a)) for v,(k,j) in zip(g,vec)))
            stop+=max(opt)
        best=stop/14
        if t==0:
            u=(sum(g[:4]),)*4+(sum(g[4:]),)*4
            d=reduce(gcd,u)
            best+=search(tuple(x//d for x in u),1,2)*Fraction(d,4)
        if left:
            for panel,is_owner in product(range(16),range(2)):
                combined=0
                for reply in range(2):
                    counts=[]
                    for v,(k,j) in zip(g,vec):
                        bit=panel>>j&1
                        rate=int((bit^k)==reply) if is_owner else 1+2*(bit==reply)
                        counts.append(v*rate)
                    scale=reduce(gcd,counts)
                    if scale:
                        combined+=scale*search(tuple(x//scale for x in counts),t,left-1)
                best=max(best,combined/(1 if is_owner else 4))
        return best
    return search((1,)*8,0,2)/8
for w in sorted({Fraction(0),Fraction(2),*((x[0]-y[0])/(y[1]-x[1]) for x,y in zip(front,front[1:]))}):
    expected=max(x+w*y for x,y in front)
    assert bound(w)==expected
    print(str(w),str(expected))
