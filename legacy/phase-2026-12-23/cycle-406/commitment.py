"""Enumerate adaptive diagnostic trees and solve private self-persuasion exactly."""
from fractions import Fraction as F
from itertools import product
from functools import cache
import json
# Balanced commissioning bank per stratum; either binary probe exposes a feature bit.
# Productive and protected outcomes are calibrated separately from a common reference bank.
bank=[]
for s,(ng,nh) in enumerate([(2,2),(12,16),(18,17),(7,16)]):
    bank.extend((s,int(i<ng),int((7*i+3)%20<nh)) for i in range(20))
mean=lambda xs:sum(xs,F(0))/len(xs)
def learn():
    return [[mean([r[k] for r in bank if r[0]==s]) for k in (1,2)] for s in range(4)]
rates=learn()
@cache
def trees(available):
    result=[0,1]
    for k in available:
        rest=tuple(x for x in available if x!=k)
        result.extend((k,l,r) for l,r in product(trees(rest),repeat=2) if l!=r)
    return tuple(result)
def output(tree,s):
    count=0
    while isinstance(tree,(tuple,list)):
        k,l,r=tree;tree=r if s>>k&1 else l;count+=1
    return tree,count
def score(tree,cost):
    owner=human=reads=F(0);slack=[F(0),F(0)]
    for s,(g,h) in enumerate(rates):
        action,n=output(tree,s)
        owner+=(10*g if action else 4)-n*cost
        human+=(2*h-1 if action else 0)
        reads+=n
        slack[action]+=(5*g-4)*(1 if action else -1)
    return tuple(x/4 for x in [owner,human,reads,*slack])
def best_mixture(records):
    # Prior mean late incentive is negative. Obedience to hold implies obedience to extract.
    assert mean([5*g-4 for g,h in rates])<0
    opts=[(r[0],[(i,F(1))]) for i,r in enumerate(records) if r[4]>=0 and r[3]>=0]
    for i,r in enumerate(records):
        for j,s in enumerate(records):
            if not r[4]>0>s[4]:continue
            w=-s[4]/(r[4]-s[4])
            opts.append((w*r[0]+(1-w)*s[0],[(i,w),(j,1-w)]))
    return max(opts,key=lambda x:x[0])
def run(cost):
    options=trees((0,1));scores=[score(t,cost) for t in options]
    i=max(range(len(options)),key=lambda i:scores[i][0])
    # Beneficiary commissions the inquiry; its utility includes the same measurement cost.
    j=max(range(len(options)),key=lambda i:(scores[i][1]-cost*scores[i][2],scores[i][0]))
    value,mix=best_mixture(scores)
    from scipy.optimize import linprog
    z=linprog([-float(r[0]) for r in scores],A_ub=[[-float(r[k]) for r in scores] for k in [3,4]],
        b_ub=[0,0],A_eq=[[1]*len(scores)],b_eq=[1])
    assert z.success and abs(-z.fun-float(value))<1e-10
    def packet(k):
        image=json.dumps(options[k])
        assert all(output(json.loads(image),s)==output(options[k],s) for s in range(4))
        return dict(tree=json.loads(image),values=list(map(str,scores[k][:3])))
    return dict(trees=len(options),stable=packet(i),human=packet(j),
                persuasion=str(value),mix=[dict(prob=str(w),tree=options[k]) for k,w in mix])
if __name__=='__main__':print(json.dumps({str(c):run(c) for c in (F(0),F(1,20))},indent=1))
