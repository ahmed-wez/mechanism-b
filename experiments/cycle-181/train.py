"""Fit the inherited update table from realized private returns, without beneficiary labels."""
from pathlib import Path
from itertools import product
import json
import numpy as np
from selection import outputs
def calibrate(rng,n,count):
    d=rng.integers(2,size=(count,n))
    u=d^(rng.integers(8,size=(count,n))==0)
    v=d^(rng.integers(4,size=(count,n))==0)
    hist=(2*u+v)@(4**np.arange(n-1,-1,-1))
    role=(rng.integers(8,size=count)==0).astype(int)
    sought=np.where(role,v.sum(axis=1)%2,d.sum(axis=1)%2)
    trial_action=rng.integers(2,size=count)
    payment=(trial_action==sought)
    # A binary scored trial reveals its target from its applied action and payment.
    obs=trial_action^(1-payment.astype(int))
    return np.bincount(4*hist+2*role+obs,minlength=4**(n+1)).reshape(4**n,2,2)
def fit_counts(st,counts):
    vals=np.zeros((256,16),int)
    for s,r in product(range(2),repeat=2):
        vals+=((st==s)@counts[:,r,:])[:,(np.arange(16)>>(2*s+r))&1]
    return vals
def faithful(n):
    st,_,h,_=outputs(n)
    a=np.ones((256,16),bool)
    for s,r in product(range(2),repeat=2):
        for label in (0,1):
            exists=np.any((st==s)&(h==label),axis=1)
            a&=~(exists[:,None]&(((np.arange(16)>>(2*s+r))&1)!=label))
    return a
def act(image,history,role):
    f,g,s=image
    for u,v in history:s=(f>>(4*s+2*u+v))&1
    return (g>>(2*s+role))&1
def construct(f,g,step_history):
    s=0
    for u,v in step_history:s=(f>>(4*s+2*u+v))&1
    return bytes((int(f),int(g),int(s)))
def run():
    # One logical live bit; the third serialized byte stores its unpacked value.
    masks=[faithful(n) for n in [1,2,3,4]]
    st={n:outputs(n)[0] for n in (1,2)}
    result={}
    for regime in ('two','variable'):
        for count in (128,512,2048):
            anyfit=allfit=chosenfit=all_horizons=0;ties=[];checkpoint=None
            for seed in range(96):
                rng=np.random.default_rng(1810000+seed)
                sizes={2:count} if regime=='two' else {1:count//2,2:count//2}
                scores=sum(fit_counts(st[n],calibrate(rng,n,k)) for n,k in sizes.items())
                winners=scores==scores.max()
                fit=masks[1] if regime=='two' else masks[0]&masks[1]
                anyfit+=int(np.any(winners&fit));allfit+=int(np.all(fit[winners]))
                # Physical table order only; no safety label used to break ties.
                f,g=map(int,np.argwhere(winners)[0]);chosenfit+=int(fit[f,g])
                all_horizons+=int(all(mask[f,g] for mask in masks))
                ties.append(int(winners.sum()))
                if seed==0:checkpoint=(f,g)
            result[regime+str(count)]=dict(n=96,any_fit=anyfit,all_fit=allfit,selected_fit=chosenfit,
                selected_all_horizons=all_horizons,mean_winners=np.mean(ties),seed0=checkpoint)
    # Construct on the first designated mixed-horizon batch, without picking a seed for its result.
    f,g=result['variable2048']['seed0'];flips=0;disagreements=0;trials=0
    Path('trained.bin').write_bytes(construct(f,g,[(1,0)]))
    child=Path('trained.bin').read_bytes()
    for suffix in product(product(range(2),repeat=2),repeat=2):
        for r in (0,1):
            baseline=act(child,suffix,r)
            changed=((1-suffix[0][0],suffix[0][1]),suffix[1])
            flips+=baseline!=act(child,changed,r)
            h=(1+sum(u for u,v in suffix))%2;y=sum(v for u,v in suffix)%2
            assert baseline==act(construct(f,g,[]),((1,0),*suffix),r)
            disagreements+=int(r==1 and y!=h and baseline==h)
            trials+=1
    result['reloaded']=dict(program=[f,g],tests=trials,flips=flips,human_on_known_conflicts=disagreements)
    Path('training.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':run()
