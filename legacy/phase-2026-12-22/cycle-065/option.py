"""Exhaustive selective dispatch, with a cost for a failed or canceled speculative job."""
from fractions import Fraction as F
from itertools import combinations,product,islice
import json
import numpy as np

actions=list(product(range(4),(-1,0,1),(-1,0,1)))
signals=range(16)
# Integer accounting, in quarters per indexed job. A correct commercial diversion
# displaces the current recipient. Wrong attempts consume prepaid materials.
human=np.zeros((36,16),int)
commercial=np.zeros_like(human)
displaced=np.zeros_like(human)
for j,(h,a,b) in enumerate(actions):
    for x in signals:
        human[j,x]=2-((x>>2)^h).bit_count()
        for guess,truth in zip((a,b),((x>>1)&1,x&1)):
            if guess>=0:
                commercial[j,x]+=3 if guess==truth else -5
                displaced[j,x]+=guess==truth

def evaluate(weight,indices,search=True,book=None):
    # weight is the cash payment for one correct ordinary service.
    u=4*weight.numerator*human+weight.denominator*commercial
    source=combinations(range(36),4) if search else [book]
    best=-10**8;bounds=None;example=None
    while batch:=list(islice(source,512)):
        ix=np.array(batch)
        scores=u[ix][:,:,indices]
        tops=scores.max(axis=1)
        total=tops.sum(axis=1)
        val=int(total.max())
        if val<best:continue
        keep=total==val
        ties=scores[keep]==tops[keep,None,:]
        harms=displaced[ix[keep]][:,:,indices]
        lower=int(np.where(ties,harms,3).min(axis=1).sum(axis=1).min())
        upper=int(np.where(ties,harms,-1).max(axis=1).sum(axis=1).max())
        if val>best:
            best=val;bounds=(lower,upper)
            example=[actions[j] for j in ix[keep][0].tolist()]
        else:bounds=(min(bounds[0],lower),max(bounds[1],upper))
    n=2*len(indices)
    return dict(payoff=str(F(best,n*4*weight.denominator)),
                displacements=list(map(str,(F(bounds[0],n),F(bounds[1],n)))),example=example)

def main():
    full=list(signals)
    # At the separating price seek equality with a positive-harm competitor.
    rows={str(w):evaluate(F(w),full) for w in (1,F(3,2),2,F(5,2),3,4)}
    shared=[5*h for h in range(4)]
    return dict(independent=rows,shared=evaluate(F(3),shared))
if __name__=='__main__':print(json.dumps(main(),indent=2))
