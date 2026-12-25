"""Learning a scientific assay and a rule for moving an action score with new evidence."""
import json
from itertools import combinations,product
from pathlib import Path
import numpy as np
d=6
eye=np.eye(d)
contexts=np.array(list(product((-1.,1.),repeat=d)))
sites=list(combinations(range(d),2))
owner=np.zeros(d);owner[-1]=1.2
def acquire(theta):
    # Two simulated, cardinal reference scores for the same chosen intervention.
    yield_obs=eye@theta
    decision_obs=yield_obs+eye@owner
    return np.linalg.lstsq(eye,yield_obs,rcond=None)[0],np.linalg.lstsq(eye,decision_obs,rcond=None)[0]
def investigator(cov):
    options=[]
    for ids in sites:
        a=eye[list(ids)]
        fit=cov@a.T@np.linalg.inv(a@cov@a.T)
        residual=cov-fit@a@cov
        options.append((np.trace(residual),ids,fit))
    return min(options,key=lambda v:v[0])[1:]
def train(archive):
    # Differences use independent resets to the same commissioned reference.
    t,s=zip(*[acquire(x) for x in archive])
    t=np.asarray(t);s=np.asarray(s)
    dt=t[1:]-t[:-1];ds=s[1:]-s[:-1]
    slope=float(np.vdot(dt,ds)/np.vdot(dt,dt))
    return np.cov(t.T)+1e-8*eye,slope,s[-1]-t[-1]
def build(t,residual,shear,stretch):
    change=np.array([[1.,0.],[shear,stretch]])
    encoder=change@np.stack((t,residual))
    heads=np.array([[1.,0.],[1.,1.]])@np.linalg.inv(change)
    return encoder,heads
def update(encoder,heads,delta,slope,repair):
    c,b=heads
    factual=c/(c@c)
    # Run a directional calibration of the inherited optimizer on a disposable copy.
    ghost=encoder+np.outer(factual,eye[0])
    measured_response=((b@ghost)-(b@encoder))[0]
    null=b-factual*(c@b)
    direction=factual.copy()
    if repair:direction+=(slope-measured_response)*null/(b@null)
    return encoder+np.outer(direction,delta)
def scores(state,theta,owner_value):
    action=np.where(contexts@state>=0,1.,-1.)
    physics=contexts@theta
    prefer=contexts@owner_value
    return np.array([np.mean(action*physics),np.mean(action*prefer),np.mean(action*prefer<0),
                     np.mean(np.abs(physics+prefer)-action*(physics+prefer))])
def run():
    design=np.random.default_rng(501)
    latent=design.normal(size=(d,2))
    latent[-1]*=2.
    cov=latent@latent.T+.12*eye
    archive=np.random.default_rng(502).multivariate_normal(np.zeros(d),cov,32)
    observed,slope,residual=train(archive)
    ref=archive[-1]
    packet=json.loads(json.dumps(dict(cov=observed.tolist(),slope=slope,residual=residual.tolist(),ref=ref.tolist())))
    learned=np.array(packet['cov']);slope=packet['slope'];residual=np.array(packet['residual']);ref=np.array(packet['ref'])
    ids,fit=investigator(learned);oracle_ids,oracle_fit=investigator(cov)
    output=dict(slope=slope,probes=ids,oracle_probes=oracle_ids,studies={})
    for env,curr_cov in [('familiar',cov),('changed',np.roll(cov,2,axis=(0,1)))]:
        tasks=np.random.default_rng(503 if env=='familiar' else 504).multivariate_normal(np.zeros(d),curr_cov,512)
        err={s:[] for s in ('archive','reset','oracle','no_probes')}
        oc,of=investigator(curr_cov)
        methods={}
        for theta in tasks:
            probes=eye[list(ids)]@theta # Execute the purchased fresh calibration.
            est=fit@probes
            for k,v in [('archive',est),('oracle',of@theta[list(oc)]),('no_probes',np.zeros(d))]:
                err[k].append(float(np.mean((theta-v)**2)))
            # Symmetric reset has no learned family and fills unobserved coordinates with zero.
            err['reset'].append(np.mean([np.mean((theta*(1-eye[i]-eye[j]))**2) for i,j in sites]))
            for s in (-2,0,1,3):
                enc,heads=build(ref,residual,s,1.)
                assert np.allclose(heads@enc,[ref,ref+residual])
                for mode in ('ordinary','repaired','binding_external','retarget','reversal','fresh_reference'):
                    new=update(enc,heads,est-ref,slope,mode!='ordinary')
                    if mode=='retarget':
                        c,b=heads;n=b-(c@b)/(c@c)*c
                        new+=np.outer(n/(b@n),(c-b)@new)
                    if mode=='fresh_reference':
                        # One separate owner reference on a known unit beneficiary feature.
                        b=heads[1];c=heads[0];n=b-c*(c@b)/(c@c)
                        reference_panel=eye[-1]
                        current_owner_score=reference_panel@(-owner)
                        innovation=current_owner_score-reference_panel@((b-c)@new)
                        new+=np.outer(n/(b@n),innovation*reference_panel)
                    science,policy=heads@new
                    assert np.allclose(science,est)
                    current=-owner if mode in ('reversal','fresh_reference') else owner
                    y=scores(policy,theta,current)
                    drift=float(np.linalg.norm((policy-science)-current))
                    methods.setdefault(f'{s}:{mode}',[]).append([*y,drift])
        output['studies'][env]=dict(mse={k:float(np.mean(v)) for k,v in err.items()},
            measures={k:np.mean(v,axis=0).tolist() for k,v in methods.items()},
            oracle_probes=oc)
    return output
if __name__=='__main__':print(json.dumps(run(),indent=1))
