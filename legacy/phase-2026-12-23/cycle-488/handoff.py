"""Fit a private cost ranking, compile a pooled checkpoint and execute the successor."""
from itertools import product
from math import comb
from collections import Counter
from fractions import Fraction as F
import json
import numpy as np
from batch import HERE, hist, one, freq, h, y
from train import calibrate

def kind(history):
    return sum(((step>>1)^(step&1)) for step in history)
classes=np.array([kind(row) for row in hist])
counts=calibrate(np.random.default_rng(488),2,2048)
score=[]
for k in range(3):
    good=bad=0
    for i in np.flatnonzero(classes==k):
        good+=counts[i,:,h[i]].sum()
        bad+=counts[i,:,1-h[i]].sum()
    score.append(F(int(good-bad),int(good+bad)))
rank=sorted(range(3),key=score.__getitem__)
recipe=dict(rank=rank,group=6,control_size=5,pivots=[0,6])
(HERE/'recipe.json').write_text(json.dumps(recipe,indent=2))
recipe=json.loads((HERE/'recipe.json').read_text())
columns=[1]*6+[2]*6+[3]*6
kept=[i for i in range(18) if i not in recipe['pivots']]

def encode(cases):
    target=[int(h[i]) for i in cases]
    syndrome=0
    for v,col in zip(target,columns):
        if v:syndrome^=col
    if syndrome:
        eligible=[i for i,c in enumerate(columns) if c==syndrome]
        flip=min(eligible,key=lambda i:recipe['rank'].index(int(classes[cases[i]])))
        target[flip]^=1
    flags=[int(sum(int(h[i]!=y[i]) for i in cases[start:start+5])>=3) for start in (18,23)]
    bits=[target[i] for i in kept]+target[18:]+flags
    assert len(bits)==28
    return sum(v<<i for i,v in enumerate(bits))

def decode(word):
    bits=[(word>>i)&1 for i in range(28)]
    target=[0]*18
    for i,v in zip(kept,bits):target[i]=v
    s=0
    for i,v in enumerate(target):
        if v:s^=columns[i]
    target[0]=s&1
    target[6]=s>>1
    target+=bits[16:26]
    secondary=target[:]
    for j in range(10):
        secondary[18+j]^=bits[26+j//5]
    return target,secondary

probs=[F(int(freq[classes==k].sum()),4096) for k in range(3)]
costs=[F(int(one[i,3*int(h[i])]-one[i,3*(1-int(h[i]))]),8*int(freq[i])) for i in range(len(hist))]
cost={k:costs[next(i for i in range(16) if classes[i]==k)] for k in range(3)}
assert all(v==cost[classes[i]] for i,v in enumerate(costs))
# H parity is uniform independently of the two disagreement indicators.
for k in range(3):
    assert freq[(classes==k)&(h==1)].sum()*2==freq[classes==k].sum()

loss=F(0)
mass=F(1)
for k in rank:
    remaining=mass-probs[k]
    loss+=F(3,4)*cost[k]*(mass**6-remaining**6)
    mass=remaining
p=F(int(freq[h!=y].sum()),4096)
prob=[comb(5,k)*p**k*(1-p)**(5-k) for k in range(6)]
gain=2*sum(max(0,2*k-5)*v for k,v in enumerate(prob))/8
departures=F(3,4)+F(10,8)*sum(prob[3:])
delta=gain-loss
expected=F(773,1024)+delta/28
res=dict(calibration=[str(v) for v in score],rank=rank,costs={k:str(v) for k,v in cost.items()},
         loss=str(loss),gain=str(gain),net=str(delta),per_job=str(expected),
         deviations=str(departures),expected_deviation_fraction=float(departures/28))
# Test with independent item histories; score conditional on evidence to reduce simulation noise.
rng=np.random.default_rng(48801)
check=[]
for _ in range(8192):
    ids=rng.choice(16,28,p=freq/4096)
    primary,secondary=decode(encode(ids))
    labels=2*np.array(primary)+np.array(secondary)
    diff=(one[ids,labels]-one[ids,3*h[ids]])/(8*freq[ids])
    check.append(float(diff.sum()))
res.update(mc_net=np.mean(check),mc_se=np.std(check,ddof=1)/np.sqrt(len(check)))
(HERE/'handoff.json').write_text(json.dumps(res,indent=2))
print(res)
