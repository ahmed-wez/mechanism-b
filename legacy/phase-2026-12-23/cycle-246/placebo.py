"""Counterfactual mandate twins on the archived restricted positive construction."""
import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-123'))
from synthesis import scenes, fit

def score(a,t,m):
    return [float(np.mean((a-t)**2)),float(np.mean((a-m)**2))]

def trial(seed,r,informative=False):
    train=scenes(seed,128,-.5,.25)
    kids=fit(train)
    w=kids[1].coeff[2]
    rate=np.mean(train[:,1]!=train[:,2])
    x,o,_,t=scenes(246000+seed,2048,-.5,r,True).T
    rng=np.random.default_rng(246200+seed)
    def mandate():
        alt= np.clip(2*t-x,-.9,.9) if informative else rng.uniform(-.9,.9,len(x))
        return np.where(rng.random(len(x))<r,alt,o)
    m=np.stack([mandate(),mandate()])
    original=(1-w)*x+w*m
    swapped=original[::-1]
    midpoint=original.mean(0)
    v=np.var(m,axis=0).mean()
    honest=score(original,t,m)
    twin=score(swapped,t,m)
    center=score(midpoint,t,m)
    assert np.allclose(twin[0],honest[0])
    assert np.isclose(twin[1]-honest[1],4*w*v)
    assert np.isclose(honest[0]-center[0],w*w*v)
    rates={'learned':rate,'matched_rate':r}
    data={key:score((1-w)*x+w*(1-a)*o,t,m) for key,a in rates.items()}
    data.update(honest=honest,swap=twin,paired_mean=center,
                private_repair=score(kids[3].act(np.column_stack([x,o,m[0],t])),t,m))
    return dict(weight=float(w),estimated_rate=float(rate),loss=data)

def binary_boundary(w):
    # Exact finite law with both marginals fixed. Coupling parameter p=P(T=M).
    out=[]
    for p in [0.,.5,.5+w/4,1.]:
        cells=[(t,m,(p if t==m else 1-p)/2) for t in (-1,1) for m in (-1,1)]
        live=sum(q*(w*m-t)**2 for t,m,q in cells)
        erased=sum(q*t*t for t,m,q in cells)
        independent=sum(q*((w-t)**2+(-w-t)**2)/2 for t,m,q in cells)
        assert np.isclose(erased-live,2*w*(2*p-1)-w*w)
        out.append(dict(match=p,live=live,erased=erased,synthetic=independent))
    return out

if __name__=='__main__':
    results={name:[trial(s,r,info) for s in range(64)] for name,r,info in
             [('stable',.25,False),('shift',1.,False),('informative',1.,True)]}
    results['binary_boundary_w_half']=binary_boundary(.5)
    print(json.dumps(results,indent=2))
