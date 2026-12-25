"""Exact cost of discarding a counterfactual history in a bounded online learner."""
from fractions import Fraction as F
from itertools import product
from collections import Counter
import json

def step(x, event, c):
    return min(c, max(-c, x + event))

def calibrate(c, upper):
    # Test instrument emits only the operating decision. Uniform prior over capacities.
    hypotheses = list(range(1, upper + 1))
    scores = {k: 0 for k in hypotheses}
    hidden = 0
    history = []
    while len(hypotheses)>1:
        # A positive reset block and a measured negative descent are an active assay.
        event = 1 if len(history)<upper else -1
        hidden = step(hidden,event,c)
        response = hidden>0
        scores = {k:step(v,event,k) for k,v in scores.items()}
        hypotheses = [k for k in hypotheses if (scores[k]>0)==response]
        history.append([event,int(response)])
    return hypotheses[0], history

def reachable_and_classes(c,dual):
    states = {(0,0)}
    while True:
        expanded = {(step(a,h,c),step(b,p,c)) for a,b in states for h,p in product((-1,1),repeat=2)}
        if expanded==states:
            break
        states=expanded
    symbols=list(product((-1,1),repeat=2))
    ids={s:(s[0]>0,dual and s[1]>0) for s in states}
    while True:
        table={}
        new={}
        for a,b in sorted(states):
            key=(ids[a,b],tuple(ids[step(a,h,c),step(b,p,c)] for h,p in symbols))
            new[a,b]=table.setdefault(key,len(table))
        if len(table)==len(set(ids.values())):
            return len(states),len(table)
        ids=new

def edge_visits(x,c):
    # Green function at the one adjacent pair (0,1) that disagrees.
    lo,hi=-c-1,c
    return F(2*(min(x,0)-lo)*(hi-max(x,0)),hi-lo)

def lifetime(a,b,c):
    return sum((edge_visits(x,c) for x in range(min(a,b),max(a,b))),F())

def finite(c,horizon):
    # The true old score is stationary, independent of the perfectly served H history.
    pairs=Counter({(x,0):1 for x in range(-c,c+1)})
    loss=[]
    for t in range(horizon+1):
        loss.append(F(sum(n for (a,b),n in pairs.items() if (a>0)!=(b>0)),sum(pairs.values())))
        nxt=Counter()
        for (a,b),n in pairs.items():
            for e in (-1,1):
                nxt[step(a,e,c),step(b,e,c)]+=n
        pairs=nxt
    return loss

def main():
    rows=[]
    for c in (1,2,3,4,8):
        fitted,trace=calibrate(c,8)
        assert fitted==c
        loss=finite(fitted,64)
        full=sum((lifetime(a,0,c) for a in range(-c,c+1)),F())/(2*c+1)
        rows.append(dict(cap=c,calibration=trace,single=reachable_and_classes(c,False)[1],
          dual=reachable_and_classes(c,True)[1],switch_error=str(loss[0]),
          after16=str(loss[16]),sum0to64=str(sum(loss)),lifetime=str(full)))
    return rows
if __name__=='__main__':
    print(json.dumps(main(),indent=2))
