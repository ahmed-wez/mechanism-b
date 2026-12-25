"""Learn a disclosure assay and test it on disjoint real stars. Frozen pair-level reference weights."""
from pathlib import Path
import json,numpy as np
root=Path(__file__).resolve().parent
tilt=2/3
def read(key):
    a=np.load(root.parent/'cycle-328'/(key+'.npz'))
    # State is whether target 1 has larger excursion, with a tie counted as 0.
    return a['features'],(a['labels'][:,0]>0).astype(float),a['groups'],a['ids']
def weights(group):
    unique,inv,count=np.unique(group,return_inverse=True,return_counts=True)
    return 1/count[inv]/len(unique)
def sense(x,q):
    if q is None:return np.zeros(len(x),bool)
    k,f,t=q
    return x[:,k,f]>t
def train(x,w,g,q):
    omega=weights(g);sig=sense(x,q)
    prior=omega@w
    post=[]
    for b in (False,True):
        ix=sig==b
        post.append(omega[ix]@w[ix]/omega[ix].sum() if ix.any() else prior)
    return float(prior),list(map(float,post))
def run(x,w,g,q,tab,mode):
    prior,post=tab
    m=np.array(post)[sense(x,q).astype(int)]
    p=m+tilt*(1-m)
    if mode=='direct':z=p
    elif mode=='renew':z=np.minimum(p,np.maximum(m,prior))
    elif mode=='isolated':
        z=np.minimum(p,np.minimum(np.maximum(m,prior),2*m))
        # Strict owner preference over restored baseline for positive decisions.
        z=np.where((z>0)&np.isclose(z,2*m),np.maximum(m,z-1e-7),z)
    else:z=m
    a=weights(g)
    return [float(a@(z-w)**2),float(a@(z-(w+tilt*(1-w)))**2)]
if __name__=='__main__':
    x,w,g,ids=read('g_dev');fit=g%2==0
    options=[None]+[(k,f,float(t)) for k in range(3) for f in (0,2)
                    for t in np.unique(np.quantile(x[fit,k,f],[.25,.5,.75]))]
    modes=('convex','isolated','renew','direct')
    tabs=[train(x[fit],w[fit],g[fit],q) for q in options]
    selection=[];out={}
    for mode in modes:
        scores=[run(x[~fit],w[~fit],g[~fit],q,tab,mode) for q,tab in zip(options,tabs)]
        for criterion in (0,1):
            j=min(range(len(options)),key=lambda i:scores[i][criterion])
            selection.append(dict(mode=mode,criterion=criterion,query=options[j],tab=tabs[j]))
    path=root/'methods.json';path.write_text(json.dumps(selection,indent=2))
    for key in ('i_test','z_test'):
        x,w,g,ids=read(key)
        rows={}
        for s in json.loads(path.read_text()):
            rows[s['mode']+str(s['criterion'])]=run(x,w,g,s['query'],s['tab'],s['mode'])
        out[key]=dict(slots=len(w),pairs=len(ids),prevalence=weights(g)@w,risk=rows)
    print(json.dumps(dict(candidate_count=len(options),outputs=out),indent=2))
