"""Audit a posted menu by scalar exhaustive best response and compare founder choices."""
from mimic import menu
from fractions import Fraction as F
from functools import cache,reduce
from math import gcd
from itertools import product
import json
rows=json.load(open('results.json'))
for timed in [False,True]:
    @cache
    def val(g,p,d,served):
        def accuracy(mask):
            a=sum(m for j,m in enumerate(g) if mask>>j&1)
            return F(max(a,sum(g)-a),sum(g))
        future=sum(accuracy(t) for t in range(1,15))/14
        best=future if served else accuracy(p)+(val(g,p,d,True) if timed else future)
        if d:
            for op,r in product(range(2),range(1,8)):
                if op and not served and r not in menu(g,p,d,timed):continue
                z=0
                for a in range(2):
                    new=tuple(m*((int((r>>j&1)==a)) if op else 1+2*((r>>j&1)==a)) for j,m in enumerate(g))
                    scale=reduce(gcd,new)
                    if scale:z+=F(sum(new),sum(g)*(1 if op else 4))*val(tuple(n//scale for n in new),p,d-1,served)
                best=max(best,z)
        return best
    earned=sum(val((1,1,1,1),p,2,False) for p in range(1,15))/14
    suffix='_timed' if timed else ''
    def revenue(name):return sum(map(F,rows[name+suffix]['means'][:2]))
    founder_out=F(1,8)+revenue('private_outside')
    weak=revenue('weak_voluntary')
    assert earned-founder_out==(F(23,784) if timed else F(-13,784))
    print(timed,'decline',founder_out,'construct weak',weak,'pass and retain copy',earned,
          'weak advantage',weak-founder_out,'copy advantage over weak',earned-weak)
