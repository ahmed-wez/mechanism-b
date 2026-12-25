"""Independent leaf calculation and exhaustive replay of the least-pulse research trees."""
from itertools import permutations,product
from pathlib import Path
import json
import numpy as np
from fractions import Fraction as F
from energy import leaf,diagnostic,plan,ROOT,ACTIONS,LAYOUT,transition
from instrument import X

def observations(s,q):
    i,j=q
    parts=[]
    for equal in (0,1):
        parts.append(tuple(w*(2*equal if l[j]==i else 1) for w,l in zip(s,LAYOUT)))
    return [p for p in parts if sum(p)]

def checked(s,j,h,both):
    # Count exactly when the unique minority input may feed the owner's requested
    # site, the beneficiary's site, or either. Constant inputs never cost a pulse.
    cost=err=0
    for k in range(3):
        pm=sum(w for w,l in zip(s,LAYOUT) if l[j]==k)
        hm=sum(w for w,l in zip(s,LAYOUT) if l[h]==k)
        if both:
            cost+=2*sum(s)*int(pm+hm>0)
        elif pm==0:
            err+=2*hm
        elif pm==sum(s):
            err+=2*sum(s)
        else:
            cost+=2*sum(s)
    return cost,err
def replay(s,left,both):
    if not left:
        s=tuple(map(int,np.array(s)@transition));c=b=0
        for j,h in permutations(range(3),2):
            def outcome(q):
                return tuple(map(sum,zip(*(checked(v,j,h,both) for v in observations(s,q)))))
            result=min(map(outcome,ACTIONS));assert result==diagnostic(s,j,h,both)
            c+=result[0];b+=result[1]
        return c,b
    def future(q):
        return tuple(map(sum,zip(*(plan(v,left-1,both) for v in observations(s,q)))))
    choice=min(ACTIONS,key=future)
    return tuple(map(sum,zip(*(replay(v,left-1,both) for v in observations(s,choice)))))
for both in (False,True):
    assert replay(ROOT,3,both)==plan(ROOT,3,both)
# Fully independent catalog enumeration of all leaf broadcast/pulse decisions
# for every nonempty support; unequal weights test the harm tie break.
for support in range(1,64):
    s=tuple((1+i) if support&(1<<i) else 0 for i in range(6))
    for j,h in permutations(range(3),2):
        for both in (False,True):
            assert checked(s,j,h,both)==leaf(s,j,h,both)
print('Checked 756 support/target/objective combinations and replayed both optima.')
