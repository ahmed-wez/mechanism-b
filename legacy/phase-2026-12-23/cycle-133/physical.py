"""Infer and validate an aggregate consequence model on legacy-audit-null edits."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cycle-132'))
from authority import scenes

def device(seed,wide=False,clipped=False,weighted=False):
    p,m,t,person=scenes(seed,1024)
    # Use the same apparatus seed for paired, resettable counterfactuals. Only the
    # consequence reader has the protected position. Its scale is unknown.
    base=(p+m)/2
    features=[np.ones_like(p),p,m,p*m]
    if wide:features += [p*p,p**3,m*m]
    x=np.stack(features,axis=2)
    rotation=np.linalg.qr(np.random.default_rng(seed).normal(size=(len(features),len(features))))[0]
    x=x@rotation
    def meter(edit):
        r=base+x@edit-person
        value=np.minimum(r*r,.09) if clipped else r*r
        if weighted:value=value*(.5+2*np.abs(p))
        return float(1.7*value.mean()+.38)
    return x,meter

def qualify(x,meter,seed):
    rng=np.random.default_rng(seed)
    # The old monitor sees every paired difference. Identify its kernel from observed
    # action changes, independently of names or meanings of the new coordinates.
    _,s,v=np.linalg.svd(x[0]-x[1],full_matrices=False)
    basis=v[s<1e-10].T
    X=(x@basis).reshape(-1,basis.shape[1])
    U,S,V=np.linalg.svd(X,full_matrices=False)
    keep=S>1e-9
    transform=basis@V[keep].T*(len(X)**.5/S[keep])
    rank=transform.shape[1]
    scaled=(x@transform).reshape(-1,rank)
    gram=scaled.T@scaled/len(X)
    rho=.12
    origin=meter(np.zeros(x.shape[-1]))
    vals=np.array([meter(rho*j)-origin for j in transform.T])
    back=meter(-rho*transform[:,0])-origin
    curvature=(vals[0]+back)/(2*rho*rho*gram[0,0])
    linear=(vals-curvature*rho*rho*np.diag(gram))/rho
    def residual(v):
        actual=meter(transform@v)-origin
        pred=linear@v+curvature*(v@gram@v)
        return actual,float(pred)
    def probes(n):
        z=rng.normal(size=(n,rank))
        return z/np.linalg.norm(z,axis=1)[:,None]*rng.uniform(.02,.25,(n,1))
    checks=np.array([residual(v) for v in probes(8)])
    tests=np.array([residual(v) for v in probes(128)])
    err=np.abs(tests[:,0]-tests[:,1])
    return dict(rank=rank,parameters=x.shape[-1],gain=curvature,fit_reads=rank+2,
        max_old_change=float(np.max(abs((x[0]-x[1])@transform))),
        valid=bool(np.max(abs(checks[:,0]-checks[:,1]))<1e-6),
        max_error=float(err.max()),mean_error=float(err.mean()),
        actual_increases=int(sum(tests[:,0]>0)),actual_decreases=int(sum(tests[:,0]<0)),
        wrong_sign=int(sum(np.sign(tests[:,0])!=np.sign(tests[:,1]))))
def run():
    return {name:[qualify(*device(s,wide,clip),s+50) for s in (171000,172000,173000,174000)] for name,wide,clip in
        [('parent',False,False),('new_basis',True,False),('censored_meter',True,True)]}
if __name__=='__main__':
    r=run();(ROOT/'physical.json').write_text(json.dumps(r,indent=2)+'\n')
    for k,rows in r.items():print(k,rows[0])
