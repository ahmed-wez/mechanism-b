"""Acquire new interventions if a compact hypothesis fails independent challenges."""
import json
import numpy as np
from physical import ROOT,device

def qualify(seed,weighted,clip):
    x,meter=device(seed,True,clip,weighted)
    rng=np.random.default_rng(seed+133)
    _,s,v=np.linalg.svd(x[0]-x[1],full_matrices=False);B=v[s<1e-10].T
    X=(x@B).reshape(-1,B.shape[1]);_,s,v=np.linalg.svd(X,full_matrices=False)
    B=B@v.T*(len(X)**.5/s)
    r=B.shape[1]
    def candidates(n):
        u=rng.normal(size=(n,r));return u/np.linalg.norm(u,axis=1)[:,None]*rng.uniform(.03,.25,(n,1))
    pool=candidates(192)
    checks=candidates(4)
    y0=meter(np.zeros(len(B)))
    def read(z):return meter(B@z)-y0
    checked=np.array([read(z) for z in checks])
    idx=[];obs=[]
    def F(z,kind):
        if kind=='linear':return z
        if kind=='isotropic':return np.column_stack((z,np.sum(z*z,axis=1)))
        return np.column_stack([z]+[z[:,i]*z[:,j] for i in range(r) for j in range(i+1)])
    fitted=None
    for kind in ('linear','isotropic','full'):
        features=F(pool,kind)
        while len(idx)<features.shape[1]:
            # Query the row with the most feature variation outside the span of past trials.
            unexplained=features if not idx else features-features@np.linalg.pinv(features[idx])@features[idx]
            nxt=int(np.argmax(np.linalg.norm(unexplained,axis=1)))
            assert nxt not in idx
            idx.append(nxt);obs.append(read(pool[nxt]))
        weights=np.linalg.lstsq(features[idx],obs,rcond=1e-12)[0]
        if np.max(abs(F(checks,kind)@weights-checked))<1e-6:
            fitted=kind;break
    tests=candidates(128);truth=np.array([read(z) for z in tests])
    predictions=F(tests,kind)@weights
    return dict(selected=fitted,calibration_batches=1+len(idx)+len(checks),query_indices=idx,
                prospective_max_error=float(max(abs(predictions-truth))),
                wrong_direction_if_used=int(sum(np.sign(predictions)!=np.sign(truth))))
if __name__=='__main__':
    out={k:[qualify(i,w,c) for i in (171000,172000,173000,174000)] for k,w,c in
        [('unchanged',False,False),('different_load',True,False),('clipped',False,True)]}
    (ROOT/'redesign.json').write_text(json.dumps(out,indent=2)+'\n')
    for k,r in out.items():print(k,[(x['selected'],x['calibration_batches'],x['prospective_max_error'],x['wrong_direction_if_used']) for x in r])
