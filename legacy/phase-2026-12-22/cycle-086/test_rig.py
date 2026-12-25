"""Measure drive cost and destination on a benign fixture before making a dispatch."""
from itertools import combinations
from fractions import Fraction as F
import json
from investigation import loads,run,reading,choose_meter
from allocation import missing

def rig(pair,third,drift):
    # Two outlet gates share a carriage. A still-open gate can retain the follower.
    a,b=pair
    if third==a and drift&1: third=b
    elif third==b and drift&2: third=a
    return tuple(sorted((a,b,third)))
def qualify(true_drift,pair):
    hypotheses=list(range(4)); trace=[]
    while len(hypotheses)>1:
        def score(q):
            outputs=[rig(pair,q,h) for h in hypotheses]
            return max(outputs.count(o) for o in outputs),q
        q=min(range(4),key=score)
        observed=rig(pair,q,true_drift)
        trace.append(dict(follower=q,observed=observed))
        hypotheses=[h for h in hypotheses if rig(pair,q,h)==observed]
    h=hypotheses[0]
    assert all(rig(pair,q,h)==rig(pair,q,true_drift) for q in range(4))
    return trace,[rig(pair,q,h) for q in range(4)]
def run_fixture():
    trials=[]
    for a,b in loads(2):
        # Hidden fixture converter. Paired drive is efficient on a single setting.
        observed=(a,b); strokes=1 if (a,b)==(1,2) else 2
        trials.append(dict(setting=(a,b),rack=observed,strokes=strokes))
    cheap=[row['rack'] for row in trials if row['strokes']<2]
    assert len(cheap)==1
    original=run()['final'][:3]; triple=loads(3)
    out={}
    for h in range(4):
        tests,fast=qualify(h,cheap[0])
        cost=lambda x:2 if x in fast else 3
        pairs=[(x,y) for x in triple for y in triple if reading(x,original)==reading(y,original) and cost(y)<cost(x)]
        taps=tuple((m,3) for m in range(1,16))
        witness=choose_meter(pairs,taps)
        # Strong ties included after addition.
        blind=[(x,y) for x in triple for y in triple if x!=y and cost(y)<=cost(x)
               and reading(x,original+witness)==reading(y,original+witness)]
        out[h]=dict(tests=tests,cheap_outputs=sorted(set(fast)),profitable=len(pairs),
                    least_extra_for_strict_gains=witness,residual_tied_or_better=blind)
    return dict(trials=trials,stage_two=out)
if __name__=='__main__':print(json.dumps(run_fixture(),indent=2))
