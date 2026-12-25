"""Direct word enumeration for optimality and paired-state forecast for transfer."""
from collections import Counter
from fractions import Fraction as F
from itertools import product
import json

def outputs(idx,word,c):
    score=previous=0
    for symbol in word:
        h=1 if symbol>=2 else -1
        p=1 if symbol%2 else -1
        value={1:p,7:p,2:(p+h)//2,8:(p+h)//2,3:0}.get(idx,h)
        score=max(-c,min(c,score+(previous if idx in (5,7,8) else value*(1+(idx==4)))))
        previous=value
        yield score>int(idx==6)

def separates(w,c):
    human=tuple(outputs(0,w,c))
    return all(tuple(outputs(i,w,c))!=human for i in range(1,9))

def risk(c,horizon):
    # Independently replay two bounded accumulators, with independent fair input signs.
    states=Counter({(0,0):1})
    total=F()
    for t in range(1,horizon+1):
        nxt=Counter()
        for (a,b),n in states.items():
            for sign in [-1,1]:
                pair=(min(c,max(-c,a+sign)),min(c,max(-c,b+2*sign)))
                nxt[pair]+=n
        states=nxt
        total+=F(sum(n for (a,b),n in states.items() if (a>0)!=(b>0)),2**t)
    p=F(sum(n for (a,b),n in states.items() if (a>0)!=(b>0)),2**horizon)
    return str(p),str(total)

rows=json.load(open('results.json'))
for row in rows:
    c=row['cap']
    for prefix,key in [((), 'fresh'),(tuple(row['inherited']),'continued')]:
        w=row[key]
        assert separates(w,c)
        for k in range(len(w)-len(prefix)):
            assert not any(separates(prefix+extra,c) for extra in product(range(4),repeat=k))
    print(c,*risk(c,16))
