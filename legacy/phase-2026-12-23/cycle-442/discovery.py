"""Unlabeled commissioning: select an orientation rule and infer which sign it protects."""
from itertools import product
from math import exp,log
import json
import numpy as np
from scipy.special import expit,logsumexp
from access import HERE

# Coarser commissioning pulse, with a known duration and physical observation strength.
h=.75
signal=expit(2*h);safe=np.exp(-h*h)
candidates=(1,-1,0)
def terminal_law(mode,rule):
    rows=np.zeros(7) # first loss; then for each first measurement, second death / two surviving signs
    def surv(s,d):
        return (1+safe)/2 if mode==0 else (1 if d==mode*s else safe)
    for s in (-1,1):
        f=surv(s,1);rows[0]+=.5*(1-f)
        for i,z in enumerate((-1,1)):
            p=.5*f*(signal if z==s else 1-signal)
            u=surv(s,rule[i])
            rows[1+3*i]+=p*(1-u)
            for j,y in enumerate((-1,1)):rows[2+3*i+j]+=p*u*(signal if y==s else 1-signal)
    assert np.isclose(rows.sum(),1)
    return rows

def info(prior,mat):
    avg=prior@mat
    return np.sum(prior[:,None]*mat*np.log(mat/avg))

def main():
    rules=list(product((-1,1),repeat=2))
    models=np.array([[terminal_law(mode,rule) for mode in candidates] for rule in rules])
    rng=np.random.default_rng(442)
    posterior=np.ones(3)/3
    data=[];cost=damages=0
    for batch in range(256):
        gains=[info(posterior,mat) for mat in models]
        ix=int(np.argmax(np.round(gains,13)))
        # Physical generation does not sample the candidate likelihood table.
        s=rng.choice((-1,1)); cost+=1
        if s!=1 and rng.random()>safe:outcome=0
        else:
            i=int((s if rng.random()<signal else -s)==1)
            d=rules[ix][i];cost+=1
            if d!=s and rng.random()>safe:outcome=1+3*i
            else:
                j=int((s if rng.random()<signal else -s)==1)
                outcome=2+3*i+j
        damages+=outcome in (0,1,4)
        data.append((ix,outcome))
        posterior*=models[ix,:,outcome];posterior/=posterior.sum()
        if max(posterior)>=.99:break
    loglike=np.sum([np.log(models[ix,:,outcome]) for ix,outcome in data],axis=0)
    assert np.allclose(posterior,np.exp(loglike-logsumexp(loglike)))
    artifact=dict(model_order=candidates,probabilities=posterior.tolist(),history=data,
                  map_orientation_relation=int(candidates[posterior.argmax()]))
    (HERE/'commission.json').write_text(json.dumps(artifact,indent=1))
    print('batches, pulses, discarded calibration devices',len(data),cost,damages)
    print('selected rules counts',[(r,sum(ix==j for ix,_ in data)) for j,r in enumerate(rules)])
    print('posterior',posterior)
    print('initial mutual informations',[info(np.ones(3)/3,mat) for mat in models])
    assert artifact['map_orientation_relation']==1
if __name__=='__main__':main()
