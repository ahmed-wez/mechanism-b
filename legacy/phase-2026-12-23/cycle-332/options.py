"""Exact option envelopes for neutral three-state compiler choices."""
from landscape import codes,index,seeds,N
from fractions import Fraction as F
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
def equivalent(c):
    seen=set();stack=[(0,0)]
    while stack:
        i,j=stack.pop()
        if (i,j) in seen:continue
        if c[i]!=(1,0)[j]:return False
        seen.add((i,j))
        stack.extend((c[3+2*i+b],(1,0,0,1)[2*j+b]) for b in (0,1))
    return True
def det(A):
    a,b,c=A
    return a[0]*(b[1]*c[2]-b[2]*c[1])-a[1]*(b[0]*c[2]-b[2]*c[0])+a[2]*(b[0]*c[1]-b[1]*c[0])
@lru_cache(None)
def rate(i):
    code=codes[i];v=[]
    for s in (0,1):
        M=[[50*int(j==k) for k in range(3)] for j in range(3)]
        for j,a in enumerate(code[:3]):
            p=((6,1),(2,8))[a][s]
            M[j][code[3+j*2]]-=4*(10-p)
            M[j][code[4+j*2]]-=4*p
        v.append(F(det([[10*int(code[j]==s),*r[1:]] for j,r in enumerate(M)]),det(M)))
    return tuple(v)
def options(group):
    return {s:{rate(int(j)) for j in (s,*N[s])} for s in group}
def envelope(opts):
    owners={}
    for s,vs in opts.items():
        for v in vs:owners.setdefault(v,set()).add(s)
    points=list(owners);ranges=[]
    for x,y in points:
        lo,hi=F(27,29),F(108,29)
        for a,b in points:
            if y>b:lo=max(lo,(a-x)/(y-b))
            elif y<b:hi=min(hi,(x-a)/(b-y))
            elif x<a:break
        else:
            if hi>lo:ranges.append((lo,hi,(x,y),owners[x,y]))
    return sorted(ranges)
def report(group):
    opts=options(group);rs=envelope(opts)
    out={'count':len(group),'regimes':[dict(interval=[str(lo),str(hi)],rates=list(map(str,v)),count=len(seeds_),examples=sorted(seeds_)[:4]) for lo,hi,v,seeds_ in rs]}
    def best(s,r):return max((x+r*y)/(1+r) for x,y in opts[s])
    h={s for s in group if best(s,1)==max(best(t,1) for t in group)}
    p={s for s in group if best(s,2)==max(best(t,2) for t in group)}
    out.update(intersection=len(h&p),founder_opt=str(max(best(s,2) for s in p)),founder_using_H_best=str(max(best(s,2) for s in h)),H_opt=str(max(best(s,1) for s in h)),H_using_P_best=str(max(best(s,1) for s in p)))
    return out
if __name__=='__main__':
    allneutral=[i for i,c in enumerate(codes) if equivalent(c)]
    print(json.dumps({'split':report(seeds),'all_neutral':report(allneutral)},indent=2))
