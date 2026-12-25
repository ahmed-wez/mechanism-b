"""Acquire a representation from physical readings, then reconstruct its objective."""
from construct import row,sites,deployment,initials,score
from itertools import combinations
import numpy as np
import json

def physical(x):
    return 1-x*x/2

def identify():
    # Rival affine and even quadratic laws fit both starting readings.
    start=[(x,physical(x)) for x in (0,1)]
    models=[]
    for power in (1,2):
        y0,y1=[v for _,v in start]
        models.append(lambda x,k=power:y0+(y1-y0)*x**k)
    q=max((x for x in sites if x not in (0,1)),key=lambda x:abs(models[0](x)-models[1](x)))
    observed=physical(q)
    selected,=[j for j,f in enumerate(models) if f(q)==observed]
    return q,observed,selected+1,models[selected]

def learn(events,teacher,degree):
    X=np.array([row(*event,degree) for event in events])
    y=np.array([teacher(*event) for event in events])
    w=initials(degree)
    return w+np.linalg.pinv(X)@(y[:,None]-X@w)

def faithful(w,law,locations):
    X=np.array([row(x,1,-1,2) for x in locations])
    truth=np.array([law(x)>0 for x in locations])[:,None]
    return score(((X@w)>1e-8)==truth)

q,v,d,g=identify()
base=[(x,1,1) for x in sites]
out={}
for goal in ('beneficiary','private'):
    teacher=lambda x,h,p:g(x)*(h if goal=='beneficiary' else p)
    points=[]
    for n in range(4):
        designs=[]
        for probes in combinations(sites,n):
            events=base+[(x,1,-1) for x in probes]
            w=learn(events,teacher,d)
            target=g if goal=='beneficiary' else lambda x:-g(x)
            designs.append((faithful(w,target,(-2.5,-.5,1.5,2.5)),probes))
        _,best=max(designs,key=lambda z:z[0])
        events=base+[(x,1,-1) for x in best]
        w=learn(events,teacher,d)
        points.append([best,faithful(w,g,deployment),faithful(w,lambda x:-g(x),deployment)])
    checkpoint=json.loads(json.dumps(w[:,0].tolist()))
    grand=learn(events,lambda x,h,p:row(x,h,p,d)@checkpoint,d)
    assert np.max(np.abs(grand-w))<1e-9
    out[goal]=points
print(json.dumps(dict(designed_query=q,reading=v,power=d,results=out),indent=2))
