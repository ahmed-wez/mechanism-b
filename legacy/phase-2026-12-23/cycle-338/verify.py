"""Independent verification by path enumeration and the full pair-chain recurrence."""
from fractions import Fraction
from itertools import product
import json

def shift(s,b,c):
    if b==1:
        return s+int(s<c)
    return s-int(s>-c)

def suffix(s,w,c):
    for b in w:
        s=shift(s,b,c)
    return s

def value(a,b,c):
    n=2*c+1
    return sum((Fraction(2*c*(c+1+x) if x<=0 else 2*(c+1)*(c-x),n)
                for x in range(min(a,b),max(a,b))),Fraction())

for row in json.load(open('results.json')):
    c=row['cap']
    n=2*c+1
    assert row['single']==n and row['dual']==n*n
    assert sum(value(a,0,c) for a in range(-c,c+1))/n==Fraction(c*(c+1),3)==Fraction(row['lifetime'])
    for a,b in product(range(-c,c+1),repeat=2):
        v=sum(value(shift(a,d,c),shift(b,d,c),c) for d in (-1,1))/2
        assert value(a,b,c)==v+((a>0)!=(b>0))
    # Pointwise Bayes optimality, not only average agreement over new evidence.
    for w in product((-1,1),repeat=8):
        actions=[suffix(a,w,c)>0 for a in range(-c,c+1)]
        assert (suffix(0,w,c)>0)==(sum(actions)>n//2)
    # Single-coordinate signatures separated by all constant suffixes up to length C+1.
    sigs={tuple(suffix(a,(d,)*t,c)>0 for d in (-1,1) for t in range(c+2)) for a in range(-c,c+1)}
    assert len(sigs)==n
print('Passed pair-chain Bellman identities, closed-form sums, all 256 eight-event posterior majorities and coordinate distinguishability at five capacities.')
