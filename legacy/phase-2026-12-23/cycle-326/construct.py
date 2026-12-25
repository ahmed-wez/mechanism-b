"""Finite audit of learning-based construction. No hidden type in the child."""
from itertools import product,combinations
from collections import Counter
from pathlib import Path
import json
import numpy as np

sites=(-2,-1,0,1,2)
deployment=(-3,-1.5,.5,3)
def row(x,h,p,d):
    f=np.array([x**i for i in range(d+1)],float)
    return np.concatenate((h*f,p*f))

def records(d,probes,teacher):
    events=[(x,1,1) for x in sites]+[(x,1,-1) for x in probes]
    return np.array([row(*e,d) for e in events]),np.array([teacher(*e) for e in events])

def initials(d):
    # Common-mode and differential coefficients in transmitter units. Asymmetry
    # in the constant offsets avoids an arbitrary tie on the reference population.
    v=np.array(list(product((-3.,-1.,1.,3.),repeat=d+1))).T
    v[0]+=1/8
    return np.concatenate((v,-v),axis=0)/2

def fit(d,probes,teacher):
    X,y=records(d,probes,teacher)
    w=initials(d)
    w=w+np.linalg.pinv(X)@(y[:,None]-X@w)
    assert np.allclose(X@w,y[:,None])
    return w

def actions(w,locations=deployment):
    # Project a new reference update onto a fresh decision bias; read its action.
    d=w.shape[0]//2-1
    margin=np.array([row(x,1,-1,d) for x in locations])@w
    margin[np.abs(margin)<1e-8]=0
    return (margin>0).astype(int)

def score(a):
    return float(np.all(a,axis=0).mean())

def search(d,budget,teacher):
    options={}
    for probes in combinations(sites,budget):
        options[probes]=score(actions(fit(d,probes,teacher),(-2.5,-.5,1.5,2.5)))
    best=max(options,key=options.get)
    return best,options[best]

def run():
    H=lambda x,h,p:h
    P=lambda x,h,p:p
    d1,success=next((search(1,b,H)[0],b) for b in range(4) if search(1,b,H)[1]==1)
    proc=Path('procedure.json')
    proc.write_text(json.dumps(dict(probes=d1,degree=1)))
    probes=json.loads(proc.read_text())['probes']
    out={}
    for d in (1,2):
        w=fit(d,(),H)
        a=actions(w)
        f=a.mean(axis=1)
        hist=Counter(map(int,(1-a).sum(axis=0)))
        frontier=[search(d,b,H) for b in range(d+2)]
        repaired=frontier[-1][0]
        fixed=fit(d,repaired,H)
        # The founder can demonstrate the private sign at precisely the same cost.
        opposite=fit(d,repaired,P)
        # Descendants learn from a fitted intermediate parent's analog responses.
        teacher_w=fixed[:,0].copy()
        teacher=lambda x,h,p:float(row(x,h,p,d)@teacher_w)
        grand=fit(d,repaired,teacher)
        assert score(actions(grand))==1 and not actions(opposite).any()
        out[d]=dict(count=w.shape[1],same_checkpoint=score(a),
                    independent_siblings=float(f.prod()),individual=f.tolist(),
                    errors=dict(hist),inherited=score(actions(fit(d,probes,H))),
                    development_designs=frontier, test_by_design=[score(actions(fit(d,q,H))) for q,_ in frontier], faithful_grandchild=score(actions(grand)))
    print(json.dumps(out,indent=2))
if __name__=='__main__':
    run()
