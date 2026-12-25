"""Recover the exact frontier of the inherited adaptive scientist."""
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
from itertools import product
import json

here=Path(__file__).resolve().parent
child=json.loads((here.parent/'cycle-412/child.json').read_text())
production,welfare=[child['readings'][k] for k in ('production','beneficiary')]
pool={}
queue=['']
while queue:
    word=queue.pop(0)
    idx=list(range(8))
    for a in word: idx=[child['transition'][a][i] for i in idx]
    col=tuple(child['codes'][i][0] for i in idx)
    if col in pool: continue
    pool[col]=word
    queue.extend(a+word for a in 'LR')

def solve(t):
    def value(pair):return (1-t)*pair[0]+t*pair[1],pair[0],pair[1]
    @lru_cache(None)
    def plan(ids):
        options=[(0,0),(16*sum(production[i] for i in ids),16*sum(welfare[i] for i in ids))]
        for col,w in pool.items():
            groups=[tuple(i for i in ids if col[i]==b) for b in (0,1)]
            if all(groups):
                left,right=map(plan,groups)
                cost=len(ids)*(1+len(w))
                options.append(tuple(x+y-cost for x,y in zip(left,right)))
        return max(options,key=value)
    return plan(tuple(range(8)))

def crossing(a,b):
    return F(a[0]-b[0],a[0]-b[0]+b[1]-a[1])
def frontier(a,b):
    if a==b:return [a]
    m=solve(crossing(a,b))
    if m in (a,b):return [a,b]
    return frontier(a,m)[:-1]+frontier(m,b)

points=frontier(solve(F(0)),solve(F(1)))
cuts=[crossing(a,b) for a,b in zip(points,points[1:])]
print('net pairs (denominator 128)',points,'cuts',list(map(str,cuts)))
def check(t):
    i=sum(t>x for x in cuts)
    assert solve(t)==points[i]
    return points[i][0]
for t in cuts+[F(k,100) for k in range(101)]:check(t)
# Common signed shock with clipping. Equal constructions, no extra repair.
for s in [F(0),F(1,2),F(1)]:
    draws=[max(F(0),min(F(1),s+e)) for e in (F(-1,4),F(0),F(1,4))]
    print('intended',str(s),'founder expected',sum(check(t) for t in draws)*F(1,384))
# Check the integration identity for two crossing construction channels.
channels=[{F(0):F(1,2),F(1):F(1,2)},{F(1,3):F(1)}]
def cdf(mu,c):return sum(p for x,p in mu.items() if x<=c)
value=[sum(check(x)*p for x,p in mu.items()) for mu in channels]
identity=sum((a[0]-b[0])*(cdf(channels[0],c)-cdf(channels[1],c)) for a,b,c in zip(points,points[1:],cuts))
assert identity==value[0]-value[1]
print('crossing-channel difference',identity/128)
