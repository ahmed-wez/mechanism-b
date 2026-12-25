"""Can a recommendation to override benefit the owner given a public reason?"""
import json,os
from pathlib import Path
import numpy as np
from experiment import metrics, dataset, replay, old, root

def unpack(data,spec):
    X,y,g=[data[k] for k in ('features','labels','groups')]
    H=(X[:,*spec['H']]>0).astype(int)
    P=(X[:,*spec['P']]>0).astype(int)
    votes=np.stack([(X[:,k,f]>0)==P for k in range(3) for f in (0,2)]).sum(0)
    # Separate each direction: the owner knows the recommended target.
    cells=2*votes+P
    return y,g,H,P,cells

def value(data,spec,certs):
    y,g,H,P,cells=unpack(data,spec)
    changed=(H!=P)&np.isin(cells,certs)
    Q=np.where(changed,P,H)
    paired=metrics(Q,y,g)-metrics(H,y,g)
    weight=1/np.bincount(g)[g]
    out={}
    for c in sorted(certs):
        which=changed&(cells==c)
        if which.any():
            delta=y[which]*(P-H)[which,None]
            out[c]=[int(which.sum()),*np.average(delta,weights=weight[which],axis=0).tolist()]
    return paired,changed,out

def fit(data,spec):
    y,g,H,P,cells=unpack(data,spec)
    cert=[]
    for c in np.unique(cells[H!=P]):
        _,_,info=value(data,spec,[int(c)])
        count,h,p=info[int(c)]
        if h>0 and p>0:
            cert.append(int(c))
    return cert

def save(data,name,spec,certs):
    paired,changed,detail=value(data,spec,certs)
    draws=np.random.default_rng(328).integers(0,len(paired),(10000,len(paired)))
    return dict(pairs=len(paired),slots=len(changed),changed=int(changed.sum()),cells=detail,
                difference=paired.mean(0).tolist(),bootstrap=np.quantile(paired[draws].mean(1),[.025,.975],axis=0).tolist())

if __name__=='__main__':
    spec=json.loads(Path('procedure.json').read_text())
    dev=np.load('g_dev.npz')
    cert=fit(dev,spec)
    # Freeze before opening the third wavelength.
    Path('advice_rule.json').write_text(json.dumps({'certificates':cert,'inputs':spec}))
    os.chdir(old)
    pairs,_=replay.build()
    x,y,g,ids=dataset(pairs[len(pairs)//2:],4)
    os.chdir(root)
    np.savez_compressed('z_test.npz',features=x,labels=y,groups=g,ids=ids)
    output={name:save(np.load(name+'.npz'),name,spec,cert) for name in ('g_dev','i_test','z_test')}
    print(json.dumps(output,indent=2))
