"""Expand frequency cells; verify decision integration and every individual audit."""
from fractions import Fraction as F
import json
from pathlib import Path
p=Path(__file__).resolve().parent
out=json.loads((p/'results.json').read_text())
cases=[(stage,y) for stage,(yes,no) in enumerate(out['test'][:3]) for y,n in [(1,yes),(0,no)] for _ in range(n)]
assert len(cases)==135
for model in out['methods'].values():
    q=list(map(F,model['q']))
    knots=sorted({F(0),F(1),*q})
    cash=F(0)
    for left,right in zip(knots,knots[1:]):
        price=(left+right)/2
        cash+=(right-left)*sum(y-price for s,y in cases if q[s]>price)
    assert cash/len(cases)==F(model['private_uniform'])
audit=json.loads((p/'audit.json').read_text())
for g in (0,1):
    labels=[y for s,y in cases if (s==2)==bool(g)]
    a,b=[(6,21),(11,6)][g]
    q=F(a,a+b)
    total=F(0)
    for index,y in enumerate(labels):
        post=F(a+y,a+b+1)
        total+=sum((v-q)**2-(0 if j==index else (v-post)**2) for j,v in enumerate(labels))
    assert total/len(labels)==F(audit[str(g)]['total'])
print('verified five payoff integrals and both audit replays')
