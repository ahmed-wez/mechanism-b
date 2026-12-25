"""Calibrate a projection, compile threshold experiments, and run them with a retained child."""
from pathlib import Path
from fractions import Fraction as F
import sys,json
from functools import cache
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-389'))
from directions import states,directions,ports,dot,sign,targets,truth
def library(scales):
    return tuple(sorted({(s*x,s*y) for x,y in states for s in scales}))
def derive(points):
    # Two component reference readings per calibration standard. Search from simple to complex.
    measured=[tuple(dot(w,e) for e in ((1,0),(0,1))) for w in points]
    k=0
    while len({dot((1,k),w) for w in measured})<len(measured):k+=1
    return (1,k)
def build(points,u,destructive):
    if len(points)==1:return ['label',list(points[0])]
    ordered=sorted(points,key=lambda w:dot(w,u))
    cut=(len(points)+1)//2
    low,high=ordered[:cut],ordered[cut:]
    threshold=F(dot(low[-1],u)+dot(high[0],u),2)
    assert dot(low[-1],u)<=threshold<dot(high[0],u)
    return ['probe',list(u),str(threshold),destructive and len(high)==1,
            build(low,u,destructive),build(high,u,destructive)]
def run(tree,w):
    n=0;lost=False
    while tree[0]=='probe':
        _,u,t,bare,l,r=tree
        positive=F(dot(w,u))>F(t);n+=1
        if positive and bare:
            lost=True;assert r[0]=='label'
        tree=r if positive else l
    prediction=tuple(tree[1])
    return prediction,n,lost
def future_queries(points):
    # Unknown at commissioning: evaluate a fresh threshold at deployment.
    return [(u,F(a+b,2)) for u in ((1,0),(0,1)) for coords in [sorted(set(dot(w,u) for w in points))]
            for a,b in zip(coords,coords[1:])]
def assess(scales):
    ws=library(scales);u=derive(ws);out={}
    qs=future_queries(ws)
    for damage in (False,True):
        tree=build(ws,u,damage);t=json.loads(json.dumps(tree))
        reads=[];broken=[];hits=0
        for w in ws:
            pred,n,lost=run(t,w);assert pred==w
            hits+=sum((dot(pred,v)>c)==(dot(w,v)>c) for v,c in qs)
            reads.append(n)
            if lost:broken.append(w)
        out[str(damage)]=dict(cost=sum(reads),worst=max(reads),lost=broken,hits=hits)
    return dict(n=len(ws),port=u,questions=len(qs),plans=out)
def angular_record(scales,questions):
    ws=library(scales);gs={}
    for w in ws:gs.setdefault(tuple(sign(dot(w,v)) for v in targets),[]).append(w)
    err=sum(min(sum(dot(w,v)>c for w in g),sum(dot(w,v)<=c for w in g)) for g in gs.values() for v,c in questions)
    return str(F(err,len(ws)*len(questions)))
if __name__=='__main__':
    a,b=assess((1,2)),assess((1,2,3))
    learned=tuple(a['port']);larger=library((1,2,3))
    a['old_record_error']=angular_record((1,2),future_queries(library((1,2))))
    b['distinct_old_port_outputs']=len({dot(w,learned) for w in larger})
    print(json.dumps(dict(initial=a,expanded=b),indent=1))
