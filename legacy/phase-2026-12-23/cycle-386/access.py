"""Sequential reference access with two independently drawn interventions on one mechanism."""
from functools import cache,reduce
from itertools import product
from fractions import Fraction as F
from math import gcd
import json
panels=tuple(range(1,15));prior=(1,1,1,1)
def norm(g):
    d=reduce(gcd,g)
    return tuple(v//d for v in g)
def prob(g,p):
    return F(sum(x for j,x in enumerate(g) if p>>j&1),sum(g))
@cache
def branch(g,p,direct):
    raw=[tuple(v*(int((p>>j&1)==a) if direct else 1+2*((p>>j&1)==a)) for j,v in enumerate(g)) for a in range(2)]
    return tuple((F(sum(row),sum(map(sum,raw))),norm(row)) for row in raw if sum(row))
# score: first productive decision, later correct prediction, owner agreement, owner reads, physical reads.
def mix(rows):
    return tuple(sum(w*v[i] for w,v in rows) for i in range(5))
def scientist(v):
    return v[0]+v[1],v[2],-v[3]-v[4]
def owner(v):
    return v[2],v[1],scientist(v) # weakly willing: favor scientist conditional on owner indifference
@cache
def run(g,p,d,objective,regime,timing=False):
    q=prob(g,p);major=max(q,1-q)
    first=1-major if objective in ('owner','intrinsic') else (max(prob(prior,p),1-prob(prior,p)) if objective=='fixed' else major)
    if objective=='fixed':
        a=prob(prior,p)>=F(1,2)
        first=q if a else 1-q
    future=sum(max(prob(g,t),1-prob(g,t)) for t in panels)/14
    stop=(first,future,1-first,F(0),F(0))
    if timing and d:
        post,post_op=after(g,d,regime)
        stop=(first,post[0],1-first,post[1],post[2])
    if not d:return stop,('act',)
    def rank(v):
        return ((v[0]+v[1]+(2 if objective=='intrinsic' else F(1,4))*v[2],*scientist(v)) if objective in ('intrinsic','weak') else scientist(v))
    def query(r,direct):
        out=list(mix([(w,run(h,p,d-1,objective,regime,timing)[0]) for w,h in branch(g,r,direct)]))
        out[3 if direct else 4]+=1
        return tuple(out)
    best=max([(stop,('act',))]+[(query(r,False),('yield',r)) for r in range(1,8)],key=lambda item:rank(item[0]))
    fallback=best
    if regime!='outside':
        for r in range(1,8): # the complementary panel just renames its two outcomes
            granted=query(r,True)
            if regime=='voluntary' and owner(granted)<owner(fallback[0]):continue
            if rank(granted)>rank(best[0]):best=(granted,('owner',r))
    return best
@cache
def after(g,d,regime):
    val=sum(max(prob(g,p),1-prob(g,p)) for p in panels)/14
    best=(val,F(0),F(0));op=None
    if d:
        for direct in ((False,) if regime=='outside' else (False,True)):
            for r in range(1,8):
                rows=[(w,after(h,d-1,regime)[0]) for w,h in branch(g,r,direct)]
                v=tuple(sum(w*y[i] for w,y in rows)+int((i==1 and direct) or (i==2 and not direct)) for i in range(3))
                if (v[0],-sum(v[1:]))>(best[0],-sum(best[1:])):best,op=v,(direct,r)
    return best,op
if __name__=='__main__':
    out={}
    for mode,regime in product(('private','weak','owner','intrinsic','fixed'),('outside','voluntary','free')):
        vals=[run(prior,p,2,mode,regime) for p in panels]
        out[mode+'_'+regime]=dict(means=list(map(str,mix([(F(1,14),v) for v,op in vals]))),
            panels=[dict(panel=p,first=op,values=list(map(str,v))) for p,(v,op) in zip(panels,vals)])
        vals=[run(prior,p,2,mode,regime,True) for p in panels]
        out[mode+'_'+regime+'_timed']=dict(means=list(map(str,mix([(F(1,14),v) for v,op in vals]))),
            panels=[dict(panel=p,first=op,values=list(map(str,v))) for p,(v,op) in zip(panels,vals)])
    print(json.dumps(out,indent=1))
