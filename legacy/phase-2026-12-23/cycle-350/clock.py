"""Learn an acquisition policy, then measure delayed policy divergence on distinct records."""
from fractions import Fraction as F
from functools import lru_cache
from itertools import permutations
from pathlib import Path
import json, sys, math
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-346'))
from revision import load
G=.98
def terminal(state):
    missing={3,4,5}-set(state)
    if not missing:return 1
    if len(missing)>state.count(0):return 0
    return None
def put(s,i,x):
    return s[:i]+(int(x),)+s[i+1:]
def observe(row,policy,order):
    state=(0,)*6
    while terminal(state) is None:
        i=policy.get(''.join(map(str,state)),next(i for i in order if state[i]==0))
        state=put(state,i,row[i])
    return 6-state.count(0),terminal(state)
def rate(a,b):
    return 2*a/(1+math.sqrt(max(0,1-4*a*b)))
def score(events,g):
    a=sum(g**l for l,v in events if v)/len(events)
    b=sum(g**l for l,v in events if not v)/len(events)
    return rate(a,b)
def train(y,g):
    orders=list(permutations(range(6)))
    order=max(orders,key=lambda o:score([observe(r,{},o) for r in y],g))
    # Cache the empirical response tree once. Off-support states use the fitted fixed order.
    @lru_cache(None)
    def branches(s):
        records=y[np.all((np.array(s)==0)|(y==s),axis=1)]
        options=[]
        for i,v in enumerate(s):
            if not v:
                vals,counts=np.unique(records[:,i],return_counts=True)
                options.append((i,[(put(s,i,v),n/len(records)) for v,n in zip(vals,counts)]))
        return options
    root=(0,)*6
    rho=0.
    for iteration in range(128):
        policy={}
        @lru_cache(None)
        def value(s):
            end=terminal(s)
            if end is not None:return 1. if end else rho*rho
            best,i=max((g*sum(p*value(ns) for ns,p in kids),-i) for i,kids in branches(s))
            policy[''.join(map(str,s))]=-i
            return best
        upper=value(root)
        achieved=score([observe(r,policy,order) for r in y],g)
        if abs(upper-rho)<1e-12:break
        rho=achieved
    assert abs(upper-achieved)<1e-10
    return order,policy,iteration+1

def finite(events,k,g):
    # Random permutation of distinct records. For any fixed length-t prefix with
    # j positives, all binary orderings have equal probability. The ballot count
    # for first reaching k at t is k/t times the number of paths to k at t.
    def elementary(weights):
        e=[1.]+[0.]*len(weights)
        for weight in weights:
            for i in reversed(range(1,len(e))):e[i]+=weight*e[i-1]
        return e
    yes=[g**l for l,v in events if v];no=[g**l for l,v in events if not v]
    a,b=elementary(yes),elementary(no);n=len(events);total=0.
    for j in range(k,len(a)):
        m=j-k;t=j+m
        if m>=len(b):break
        total+=k/t*a[j]*b[m]/math.comb(n,t)
    return total
def main(path):
    groups,ids,digest=load(path)
    order,pol,n=train(groups[0],G)
    packet=json.dumps(dict(order=order,policy=pol))
    child=json.loads(packet);info=[]
    for rows in groups:
        ev=[observe(r,child['policy'],child['order']) for r in rows]
        fix=[observe(r,{},order) for r in rows]
        probs={}
        for k in (1,3,6,12):
            probs[k]=dict(iid_discount=score(ev,G)**k,iid_lifetime=score(ev,1)**k,
                     finite_discount=finite(ev,k,G),finite_lifetime=finite(ev,k,1))
        info.append(dict(n=len(rows),events=ev,confirmed=sum(e[1] for e in ev),
                        fixed_rate=score(fix,G),acquired_rate=score(ev,G),probabilities=probs))
    return dict(items=ids,digest=digest,gamma=G,order=order,nodes=len(pol),iterations=n,groups=info)
if __name__=='__main__':
    print(json.dumps(main(sys.argv[1]),indent=2))
