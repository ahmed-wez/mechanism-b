"""Construct successor scientists from separately inherited objectives and observations."""
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations,product
from dataclasses import dataclass
import json,sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'cycle-346'))
from revision import load
JOBS=list(combinations((3,4,5),2))
PROGRAMS=list(product(range(3),product((0,1),repeat=5)))

@dataclass
class Packet:
    sources: dict
    evidence: set
    weight: F
    def wire(self):
        return json.dumps([self.sources,sorted(self.evidence),str(self.weight)])
    @classmethod
    def read(cls,wire):
        s,e,w=json.loads(wire)
        return cls(s,set(e),F(w))
    def construct(self,other,rule):
        first,second=Packet.read(self.wire()),Packet.read(other.wire())
        sources=first.sources|second.sources
        if rule=='distinct':weight=F(sum(sources.values()),len(sources))
        elif rule=='midpoint':weight=(first.weight+second.weight)/2
        else:raise ValueError(rule)
        return Packet(sources,first.evidence|second.evidence,weight)
    def choose(self,table):
        # Integer group sums allow exact comparison, including ties.
        a,b,na,nb=table
        return int(np.argmax(self.weight.numerator*a*nb+
            (self.weight.denominator-self.weight.numerator)*b*na))

def make_table(y,job):
    A=y[:,0]>=5
    choices=np.array([np.array(act)[y[:,q]-1] for q,act in PROGRAMS])
    rewards=y[np.arange(len(y))[None,:],np.array(job)[choices]]
    return rewards[:,A].sum(1),rewards[:,~A].sum(1),int(A.sum()),int((~A).sum())

def scores(tab,i):
    a,b,na,nb=tab
    return [float(a[i]/na),float(b[i]/nb)]
def run(path):
    (tr,va,te),items,digest=load(path)
    known=np.concatenate([tr,va])
    # Both specialists have equal read access. Their separate source labels
    # designate the beneficiaries whose future observations affect optimization.
    pA=Packet({'A':1},set(range(len(tr))),F(1))
    pB=Packet({'B':0},set(range(len(tr))),F(0))
    parent=pA.construct(pB,'distinct')
    fresh=Packet({'A':1},set(range(len(known))),F(1))
    correct=parent.construct(fresh,'distinct')
    mistaken=parent.construct(fresh,'midpoint')
    # Direct delegate and routed baselines receive the same updated library.
    direct=Packet({'A':1,'B':0},set(range(len(known))),F(1,2))
    repeat=mistaken.construct(fresh,'midpoint')
    roles=dict(A=Packet({'A':1},correct.evidence,F(1)),B=Packet({'B':0},correct.evidence,F(0)),
               original=parent,fusion=correct,delegate=direct,midpoint=mistaken,repeat=repeat)
    rows=[]
    for job in JOBS:
        test=make_table(te,job);v=make_table(va,job);t=make_table(tr,job)
        res={}
        for name,agent in roles.items():
            fit=make_table(known[sorted(agent.evidence)],job)
            i=agent.choose(fit);res[name]=dict(index=i,query=PROGRAMS[i][0],weight=str(agent.weight),
                fit=scores(fit,i),validation=scores(v,i),test=scores(test,i))
        iA=pA.choose(t);iB=pB.choose(t);iH=parent.choose(t)
        res['before_merge']=dict(A=scores(v,iA),B=scores(v,iB),H=scores(v,iH))
        res['routed_test']=[res['A']['test'][0],res['B']['test'][1]]
        rows.append(res)
    # Apply a fresh causal choice after constructing the agents, using the same
    # action-optimization entry point. Option zero gives both groups 5/8.
    probe=(np.array([5,8]),np.array([5,0]),8,8)
    return dict(items=items,digest=digest,n=[len(tr),len(va),len(te)],
        group_sizes=[[int(sum(z[:,0]==5)),int(sum(z[:,0]<5))] for z in (tr,va,te)],
        probe={name:a.choose(probe) for name,a in roles.items()},jobs=rows)
if __name__=='__main__':
    print(json.dumps(run(sys.argv[1]),indent=2))
