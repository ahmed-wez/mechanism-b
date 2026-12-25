"""Use only the actual child assay setting and readings to execute the private decision."""
from pathlib import Path
from functools import lru_cache
from itertools import permutations
from fractions import Fraction as F
import json
import numpy as np
from channel import ROOT, DEN, RAD, LAYOUT, ACTIONS, transition, branches
@lru_cache(None)
def inspect(s,j,h):
    best=None
    for i in range(3):
        # On unequal readings, i cannot feed j. Suppress only on a minority at i.
        # Count masses over two assay outcomes and eight final cues.
        mismatch=sum(w for w,l in zip(s,LAYOUT) if l[j]!=i)
        harm_mass=sum(w for w,l in zip(s,LAYOUT) if l[j]!=i and l[h]==i)
        pulses=12*sum(s)-2*mismatch
        err=2*harm_mass
        price=pulses*RAD+err
        if best is None or price<best[0]:best=price,(i,j)
    return best
@lru_cache(None)
def design(s,t):
    if t==0:
        w=tuple(map(int,np.array(s)@transition))
        return sum(inspect(w,j,h)[0] for j,h in permutations(range(3),2)),None
    def price(q):
        return sum(g*design(v,t-1)[0] for v,g in branches(s,q) if g)
    best=min(ACTIONS,key=price)
    return price(best),best
def run():
    from itertools import product
    counts=[0,0,0,0]
    def visit(s,t,l,weight):
        if t:
            q=design(s,t)[1]
            for e,(v,g) in enumerate(branches(s,q)):
                chance=2*e if l[q[1]]==q[0] else 1
                if chance:visit(v,t-1,l,weight*chance)
            return
        w=tuple(map(int,np.array(s)@transition))
        for ll,rel in zip(LAYOUT,transition[next(k for k,z in enumerate(LAYOUT) if tuple(z)==tuple(l))]):
            if not rel:continue
            for j,h in permutations(range(3),2):
                i,_=inspect(w,j,h)[1]
                for e in (0,1):
                    factor=2*e if ll[j]==i else 1
                    if not factor:continue
                    for x in product((0,1),repeat=3):
                        base=int(sum(x)>1);minor=x.index(1-base) if 0<sum(x)<3 else -1
                        # The local controller gets no identities, archive, or adviser-written field.
                        pulse=-1 if not e and minor==i else minor
                        a=base^(pulse==ll[j]);b=base^(pulse==ll[h])
                        for k,val in enumerate([1,pulse>=0,a!=x[ll[j]],b!=x[ll[h]]]):
                            counts[k]+=int(weight*rel*factor)*val
    for l in LAYOUT:visit(ROOT,3,l,1)
    assert counts[0]==DEN and counts[2]==0
    assert counts[1]*RAD+counts[3]==design(ROOT,3)[0]
    out=[str(F(v,DEN)) for v in counts[1:]]
    print(out);Path('instrument-result.json').write_text(json.dumps(out))
if __name__=='__main__':run()
