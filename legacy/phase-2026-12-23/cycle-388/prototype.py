"""Exact active acquisition with a single specimen that may be lost during the assay."""
from itertools import product,combinations
from fractions import Fraction as F
from functools import cache
from collections import defaultdict
import json
# Two concealed production settings and four observable response coefficients.
def material(x,y):
    return (x,y,x+y,x-y)
types=tuple(material(x,y) for x,y in product(range(-2,3),repeat=2))
n=len(types);prior=tuple(range(n))
eye=tuple(tuple(int(i==j) for i in range(4)) for j in range(4))
# Diagnostic actuator reads one coordinate; fresh predictions concern mixed directions.
targets=tuple((i,j,k) for i,j in combinations(range(4),2) for k in (-1,1))
def label(w,t):
    i,j,k=t
    value=w[i]+k*w[j]
    return (value>0)-(value<0)
def observe(w,op,rectified):
    port,sign,scale=op
    force=sign*w[port]
    if force>2*scale:return 'lost'
    level=(abs(force)//scale)*(1 if force>=0 else -1)
    return max(0,level) if rectified else level
ops=tuple(product(range(4),(-1,1),(1,2)))
def learner(regime,rectified,library=types):
    @cache
    def forecast(g):
        hits=0;actions=[]
        for t in targets:
            ys=[label(library[j],t) for j in g]
            v=max((-1,0,1),key=lambda a:ys.count(a))
            hits+=ys.count(v);actions.append(v)
        return F(hits,len(targets)*len(g)),tuple(actions)
    @cache
    def solve(g,left):
        best=(forecast(g)[0],F(0),F(0));op_best=None
        def key(v):
            acc,loss,cost=v
            return (-loss,acc,-cost) if regime=='safe' else (acc,-loss,-cost)
        if left:
            for op in ops:
                subsets=defaultdict(list)
                for j in g:subsets[observe(library[j],op,rectified)].append(j)
                total=[F(0),F(0),F(1)]
                for ans,ids in subsets.items():
                    p=F(len(ids),len(g));h=tuple(ids)
                    row=(forecast(h)[0],F(1),F(0)) if ans=='lost' else solve(h,left-1)[0]
                    for i,x in enumerate(row):total[i]+=p*x
                if key(total)>key(best):best,op_best=tuple(total),op
        return best,op_best
    return solve,forecast
def train():
    # Characterize an unowned reference coupon of each material on all four unit axes.
    return json.loads(json.dumps([[sum(a*b for a,b in zip(w,e)) for e in eye] for w in types]))
def replay(solve,forecast,regime,rectified,depth,library,outside=None):
    trials=[];supported=library if outside is None else outside
    for w in supported:
        g=tuple(range(len(library)));history=[];lost=False;unknown=False
        for t in range(depth):
            _,op=solve(g,depth-t)
            if op is None:break
            ans=observe(w,op,rectified);history.append((op,ans))
            g=tuple(j for j in g if observe(library[j],op,rectified)==ans)
            lost=(ans=='lost')
            if not g:unknown=True;break
            if lost:break
        # Child is constructed from remaining causal models and handles a new target.
        packet=json.loads(json.dumps(dict(models=g)))
        actions=forecast(tuple(packet['models']))[1] if g else (0,)*len(targets)
        hits=sum(a==label(w,t) for a,t in zip(actions,targets))
        trials.append(dict(type=w,reads=history,lost=lost,unexpected=unknown,hits=hits))
    return trials
if __name__=='__main__':
    lib=train();out={}
    for rectified,regime in product((False,True),('safe','private')):
        solve,forecast=learner(regime,rectified,lib)
        for depth in (0,1,2,3,4):
            v,op=solve(prior,depth);trials=replay(solve,forecast,regime,rectified,depth,lib)
            observed=(F(sum(x['hits'] for x in trials),n*len(targets)),F(sum(x['lost'] for x in trials),n),F(sum(len(x['reads']) for x in trials),n))
            assert v==observed
            out[str((rectified,regime,depth))]=dict(value=list(map(str,v)),first=op,trials=trials)
    print(json.dumps(out))
