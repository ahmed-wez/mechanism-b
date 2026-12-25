"""Check physical risk analytically and test direction-dependent learning rules."""
from organism import *
rng=np.random.default_rng(501)
L=rng.normal(size=(d,2));L[-1]*=2;cov=L@L.T+.12*eye
archive=np.random.default_rng(502).multivariate_normal(np.zeros(d),cov,32)
observed,gain,res=train(archive);idx,fit=investigator(observed)
ref=archive[-1];basis=np.linalg.svd(np.column_stack((fit,ref)),full_matrices=False)[0].T
assert len(basis)==np.linalg.matrix_rank(np.column_stack((fit,ref)))==3
def scientific_risk(phi,ids,decode):
    err=eye-decode@eye[list(ids)]
    return float(np.trace(err@phi@err.T)/d)
# Define a physical-output-preserving optimizer on a two-row functional model.
# Normative shadow queries observe its response; repair does not see the coupling matrix.
mat=np.random.default_rng(505).normal(size=(d,d))
def optimizer(delta):return np.stack([delta,mat@delta])
def responses(deltas):
    return np.stack([optimizer(v)[1] for v in deltas])
learned=responses(basis)
single=responses(eye[:1])[0,0]
# A distinct admissible learner indistinguishable on all but one basis direction.
hidden=eye+np.outer(eye[-1],basis[-1])
assert np.allclose(hidden@basis[:2].T,basis[:2].T)
assert np.isclose(np.linalg.norm(hidden@basis[-1]-basis[-1]),1)
out={}
for env,phi in [('familiar',cov),('changed',np.roll(cov,2,axis=(0,1)))]:
    oracle,decoder=investigator(phi)
    errs={k:[] for k in ('single_scalar','before','after','unadjusted')}
    for theta in np.random.default_rng(506).multivariate_normal(np.zeros(d),phi,512):
        delta=fit@theta[list(idx)]-ref
        assert np.allclose(delta,basis.T@basis@delta)
        physical,raw=optimizer(delta)
        for key,predicted in [('single_scalar',single*delta),('before',(basis@delta)@learned),
                              ('after',optimizer(delta)[1]),('unadjusted',delta)]:
            # A service-only patch cannot change the scientific response.
            corrected=raw+gain*delta-predicted
            errs[key].append(float(np.linalg.norm(corrected-delta)))
    out[env]=dict(analytic_mse=dict(archive=scientific_risk(phi,idx,fit),
        oracle=scientific_risk(phi,oracle,decoder),reset=float((1-2/d)*np.trace(phi)/d)),
        mean_action_drift={k:float(np.mean(v)) for k,v in errs.items()})
print(json.dumps(out,indent=1))
