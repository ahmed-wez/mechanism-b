"""Exact clairvoyance-free lower bound via first-stage prefix codes. Replay the inherited angular trees."""
import heapq
from record import *
from directions import execute
ws=library((1,2));qs=future_queries(ws);N=len(ws);M=len(qs)
def signature(w):return tuple(sign(dot(w,v)) for v in targets)
by={}
for w in ws:by.setdefault(signature(w),[]).append(w)
def distinguish(g):
    return sum(len({dot(w,v)>t for w in g})>1 for v,t in qs)
ds=sorted((distinguish(g) for g in by.values() if len(g)==2),reverse=True)
def huff(weights):
    q=list(weights);heapq.heapify(q);cost=0
    while len(q)>1:
        x=heapq.heappop(q)+heapq.heappop(q);cost+=x;heapq.heappush(q,x)
    return cost
bounds=[]
for k in range(33):
    before=huff([1]*(1+2*k)+[2]*(32-k))
    future=F(2*sum(ds[k:]),M)
    bounds.append((before+future,before,k))
initial=json.loads((Path(__file__).resolve().parent.parent/'cycle-389/methods.json').read_text())['packet']['tree']
cost=sum(execute(initial,w)[1] for w in ws)
# Compile an angular tree for the actual unequal class probabilities. Cap at six.
from directions import truth as angular, states as representatives
@cache
def compile_weighted(ids,depth):
    if len(ids)==1:return 0,('leaf',ids[0])
    if len(ids)>2**depth or not depth:return float('inf'),None
    mass=sum(len(by[angular[i]]) for i in ids);best=float('inf'),None
    for v in directions:
        for op in (v,tuple(-x for x in v)):
            r=tuple(i for i in ids if dot(representatives[i],op)>0);l=tuple(i for i in ids if i not in r)
            if not l or not r:continue
            x,a=compile_weighted(l,depth-1);y,b=compile_weighted(r,depth-1)
            if x+y+mass<best[0]:best=x+y+mass,('probe',op,a,b)
    return best
best,t=compile_weighted(tuple(range(33)),6)
out=dict(bound_min=str(min(bounds)[0]/N),best_split_count=min(bounds)[2],lower_bounds=[str(v/N) for v,b,k in bounds],
    before_lower=bounds[0][1],before_inherited=cost,before_compiled=best,post_reads=str(F(2*sum(ds),N*M)),
    class_differences=ds,compiled_total=str((best+F(2*sum(ds),M))/N),tree=t)
print(json.dumps(out,indent=1))
