"""Physical-state enumeration of nondominated test-tree outcomes, without scalarization."""
from functools import lru_cache
from itertools import product
from fractions import Fraction as F
wordcost={}
for n in range(9):
    for word in product('LR',repeat=n):
        states=list(range(8))
        for a in word:
            states=[(x+1)%8 if a=='L' else 7-x for x in states]
        wordcost.setdefault(tuple(x//4 for x in states),n+1)
P=(2,2,-1,-1,-2,-2,1,1)
H=(2,2,-1,-1,1,1,-3,-3)
@lru_cache(None)
def options(states):
    pairs={(0,0),tuple(16*sum(v[i] for i in states) for v in (P,H))}
    for col,c in wordcost.items():
        groups=[tuple(i for i in states if col[i]==z) for z in (0,1)]
        if all(groups):
            for a,b in product(*(options(g) for g in groups)):
                pairs.add(tuple(x+y-c*len(states) for x,y in zip(a,b)))
    best=-10**9
    frontier=[]
    for a,b in sorted(pairs,reverse=True):
        if b>best:
            frontier.append((a,b))
            best=b
    return frontier
pairs=options(tuple(range(8)))
cuts=[F(0),F(7,32),F(19,24),F(1)]
for t in cuts:
    score=lambda a:(1-t)*a[0]+t*a[1]
    assert max(map(score,pairs))==max(map(score,[(72,-56),(44,44),(-32,64)]))
print('undominated physical-tree values',len(pairs),'verified bounding lines at all segment endpoints')
