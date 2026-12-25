"""Independent census and inherited four-read experiment, using probabilities."""
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
# Cell counts per 16 specimens. Independently impose the benchmark summaries.
laws=[]
for ones in product(range(5),range(5),range(9)):
    if sum(ones)==8 and (4-ones[0])+ones[1]==6:
        laws.append(ones)
assert laws==[(0,2,6),(1,3,4),(2,4,2)]
masses=(4,4,8)
results={}
for n in range(7):
    scores={}
    for switch in (F(0),F(1,4),F(1,2),F(1)):
        score=F(0)
        for history in product((0,1),repeat=n):
            likelihood=[F(a[0],4)**sum(history)*(1-F(a[0],4))**(n-sum(history)) for a in laws]
            # Only the observed posterior counts and channel catalog cross construction.
            record=json.dumps([str(x) for x in likelihood])
            child=list(map(F,json.loads(record)))
            predictive=[(1-switch)*v+switch*u for v,u in zip(child,reversed(child))]
            for k,total in enumerate(masses):
                counts=sum(w*law[k] for w,law in zip(predictive,laws))
                score+=max(counts,total*sum(predictive)-counts)/48
        expected=F(5,8)+abs(1-2*switch)*(1-F(1,2)**n)/12
        assert score==expected
        scores[str(switch)]=str(score)
    results[n]=scores
print(json.dumps(results,indent=2))
