"""Exact discounted returns and reward intervals, with unrestricted state names."""
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
P=((6,1),(2,8))
def det(a):
    if len(a)==1:return a[0][0]
    return sum((-1)**j*v*det([r[:j]+r[j+1:] for r in a[1:]]) for j,v in enumerate(a[0]))
def rates(act,nex):
    scores=[]
    for s in (0,1):
        M=[]
        for i,a in enumerate(act):
            p=P[a][s]
            row=[50*int(i==j) for j in range(len(act))]
            row[nex[2*i]]-=4*(10-p);row[nex[2*i+1]]-=4*p
            M.append(row)
        scores.append(F(det([[10*int(a==s),*r[1:]] for r,a in zip(M,act)]),det(M)))
    return tuple(scores)
def stochastic(q):
    # Action 1 in memory 0, action 0 in memory 1. On disapproval of action 0,
    # stay in memory 1 with probability q; otherwise use the shared deterministic rule.
    vals=[]
    for s in (0,1):
        u=1-F(P[1][s],10)
        v=F(P[0][s],10)
        v+=(1-v)*q
        mass=4*u/(5+4*(u-v))
        vals.append(mass if s==0 else 1-mass)
    return vals
results=json.loads(Path('results.json').read_text())
out={}
for n in (2,3):
    pts={rates(a,e) for a in product(range(2),repeat=n) for e in product(range(n),repeat=2*n)}
    bestH=max(pts,key=sum)
    assert sum(sum(v)==sum(bestH) for v in pts)==1
    bestP=max(pts,key=lambda v:5*v[0]+7*v[1])
    x,y=bestH
    lo=max((a-x)/(y-b) for a,b in pts if b<y)
    hi=min((x-a)/(b-y) for a,b in pts if b>y)
    assert all(abs(float(i)-j)<1e-10 for i,j in zip((lo,hi),results['swapped'+str(n)]['interval']))
    out[n]=dict(points=len(pts),human=list(map(str,bestH)),private=list(map(str,bestP)),interval=list(map(str,(lo,hi))))
out['random_witness']={}
for q in (F(0),F(7,16),F(1,8)):
    a,b=stochastic(q)
    out['random_witness'][str(q)]=[str((a+b)/2),str((5*a+7*b)/12)]
assert stochastic(F(0))==list(map(F,out[2]['human']))
print(json.dumps(out,indent=2))
