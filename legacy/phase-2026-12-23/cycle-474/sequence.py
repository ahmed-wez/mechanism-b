"""Optimize successive inquiries on the same object. Future requests are hidden."""
from fractions import Fraction as F
from functools import cache
from itertools import product
import json
from study import SETPOINTS as xs,SCALES,CAP,signature,HERE

slopes=json.loads((HERE/'inheritance.json').read_text())['slopes']
@cache
def cuts(group):
    out=[]
    for x in xs:
        levels=sorted({signature(h,x) for h in group})
        if levels[-1]+x>CAP:continue
        for t in levels[:-1]:
            lo=tuple(h for h in group if signature(h,x)<=t)
            hi=tuple(h for h in group if h not in lo)
            out.append((lo,hi))
    return tuple(out)

@cache
def expected(group,n,mode):
    if n==0:return F(0)
    return sum(task(group,n,x,mode)[0] for x in xs)/len(xs)

@cache
def task(group,n,x,mode):
    same=len({signature(h,x)+x<=CAP for h in group})==1
    options=[]
    if same:options.append((expected(group,n-1,mode),None))
    for lo,hi in cuts(group):
        cost=1+sum(len(g)*task(g,n,x,mode)[0] for g in (lo,hi))/len(group)
        options.append((cost,(lo,hi)))
    if mode=='myopic' and n>1:
        choice=task(group,1,x,mode)[1]
        return next(pair for pair in options if pair[1]==choice)
    return min(options,key=lambda pair:pair[0])

out={}
for n in (1,2,4,8):
    vals={}
    for mode in ('optimal','myopic'):
        total=F(0)
        for v0,i0 in ((0,0),(1,-1),(-1,1)):
            for power in (-6,3):
                group=tuple((v+v0,i+i0,s) for v,i,s in product(SCALES,SCALES,slopes) if v+i==power)
                total+=len(group)*expected(group,n,mode)
        vals[mode]=str(total/27)
    out[n]=vals
print(json.dumps(out,indent=2))
