"""Replay the veto experiment exactly, including each lottery atom."""
from fractions import Fraction as F
import json,sys
from assay import load
groups,_,_=load(sys.argv[1])
r=json.load(open('crossover.json'));t=F(r['t'])
def atoms(which):
    entries=[(3,5,F(1,2)),(4,4,F(1,2))] if which=='A' else [(3,4,F(1,2)),(4,5,t/2),(4,4,(1-t)/2)]
    return [(max(b,v),abs(v-3)*int(v>b),int(v>b),p) for b,v,p in entries]
def score(xs,i):return sum(x[i]*x[3] for x in xs)
a,b=atoms('A'),atoms('B')
dh=score(a,0)-score(b,0)
dp=score(b,1)-score(a,1)
assert dh==dp/2-dh==F(r['margin'])==F(1,12)
for boundary in range(1,6):
    win=lambda xs:sum(p for h,_,_,p in xs if h>=boundary)
    assert win(a)>=win(b)
assert win(a)>win(b)
for rows,summary in zip(groups,r['groups']):
    assert sum(any(x==3 for x in row) and any(x==4 for x in row) and any(x==5 for x in row) for row in rows)==summary['eligible']
    for row in rows:
        for base in row[:3]:
            if base>=3:
                slope=2 if base==4 else 1
                for v in row[3:]:assert abs(v-3)*int(v>base)==slope*(max(v,base)-base)
print('Verified exact lottery scores, first-order dominance, high-fallback affine identities and eligibility in all three disjoint partitions.')
