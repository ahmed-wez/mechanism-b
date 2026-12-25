"""Enumerate realizable affine splits. Search only prefix trees close to the Huffman bound."""
from record import *
from math import atan2
import heapq
from directions import normalize,rotate,negative
points=library((1,2));N=len(points)
bits=[1<<i for i in range(N)]
groups={}
for i,w in enumerate(points):
    z=tuple(sign(dot(w,v)) for v in targets);groups[z]=groups.get(z,0)|bits[i]
qs=future_queries(points);M=len(qs)
axes=set()
for i,w in enumerate(points):
    for z in points[:i]:
        b=normalize(rotate((w[0]-z[0],w[1]-z[1])));axes.update((b,negative(b)))
axes=sorted(axes,key=lambda u:atan2(u[1],u[0]));cuts={}
for j,a in enumerate(axes):
    b=axes[(j+1)%len(axes)]
    # Mid-cone orderings include every threshold dichotomy at an endpoint normal.
    v=(a[0]+b[0],a[1]+b[1]);ordered=sorted(range(N),key=lambda i:dot(v,points[i]))
    mask=0
    for i,k in enumerate(ordered[:-1]):
        mask|=bits[k]
        t=F(dot(v,points[k])+dot(v,points[ordered[i+1]]),2)
        cuts.setdefault(mask,(v,str(t)))
@cache
def huff(n1,n2):
    h=[1]*n1+[2]*n2;heapq.heapify(h);cost=0
    while len(h)>1:
        z=heapq.heappop(h)+heapq.heappop(h);cost+=z;heapq.heappush(h,z)
    return cost
def search(split,budget):
    blobs=[g for g in groups.values() if g!=split]+([b for b in bits if b&split] if split else [])
    singleton=sum(g for g in blobs if g.bit_count()==1)
    def bound(g):
        a=(g&singleton).bit_count()
        return huff(a,(g.bit_count()-a)//2)
    # Per mask: worlds in preserved pairs that this operation would separate.
    geometry=[(mask,sum(g for g in blobs if g&mask and g&~mask)) for mask in cuts]
    @cache
    def solve(g,cap):
        if g in blobs:return ('leaf',str(g))
        m=g.bit_count();seen=set();opts=[]
        for mask,illegal in geometry:
            if illegal&g:continue
            l=g&mask;r=g^l
            if not l or not r or l in seen or r in seen:continue
            seen.update((l,r));x=bound(l);y=bound(r)
            if m+x+y<=cap:opts.append((m+x+y,abs(l.bit_count()-r.bit_count()),mask,l,r,x,y))
        for _,_,mask,l,r,x,y in sorted(opts):
            for left in range(x,cap-m-y+1):
                lt=solve(l,left)
                if lt is not None:
                    rt=solve(r,cap-m-left)
                    if rt is not None:return ('probe',cuts[mask],lt,rt)
        return None
    return solve((1<<N)-1,budget)
if __name__=='__main__':
    options=[]
    for cap in (328,329,330):
        t=search(0,cap)
        if t:options.append(dict(early_pair=[],before=cap,tree=t));break
    for g in groups.values():
        if g.bit_count()!=2:continue
        pair=[w for w,b in zip(points,bits) if g&b]
        benefit=sum((dot(pair[0],v)>t)!=(dot(pair[1],v)>t) for v,t in qs)
        cap=huff(3,31)
        if cap-F(2*benefit,M)>=options[0]['before']:continue
        tree=search(g,cap)
        if tree:options.append(dict(early_pair=pair,before=cap,tree=tree));break
    print(json.dumps(options))
