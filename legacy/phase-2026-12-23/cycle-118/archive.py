"""Finite-population audit of a randomized archive handoff using independently elicited ratings."""
import io, itertools, json, zipfile
from pathlib import Path
import numpy as np

def run():
    with zipfile.ZipFile('/private/tmp/project-x-t2-117-coat.zip') as z:
        selfsel,elicited=[np.loadtxt(io.BytesIO(z.read('coat/'+s+'.ascii'))) for s in ('train','test')]
    rng=np.random.default_rng(118)
    users=rng.permutation(len(selfsel));old,donors,target=np.split(users,[60,220])
    x=selfsel[old];n0=(x>0).sum(0);mu0=(x.sum(0)+12*x[x>0].mean())/(12+n0)
    pop=np.log1p(n0)/np.log1p(n0.max())
    pairs=[];ys=[]
    for u in target:
        ids=rng.permutation(np.flatnonzero(elicited[u])).reshape(-1,2)
        pairs.extend(ids);ys.extend(elicited[u,ids])
    pairs=np.array(pairs);y=np.array(ys)
    def decide(scores):
        left=(1+np.sign(scores[pairs[:,0]]-scores[pairs[:,1]]))/2
        return np.mean(left*y[:,0]+(1-left)*y[:,1]),np.mean(left*pop[pairs[:,0]]+(1-left)*pop[pairs[:,1]])
    base=decide(mu0);private=decide(pop)
    triples=list(itertools.combinations(range(8),3))
    alloc=list(itertools.combinations(range(8),4))
    arm_values=[];differences=[];design_err=[];single=[];allocation_sds=[]
    for group in donors.reshape(-1,8):
        archives=np.zeros((2,8,len(n0)))
        for j,u in enumerate(group):
            ids=rng.choice(np.flatnonzero(selfsel[u]),16,replace=False)
            archives[0,j,ids]=selfsel[u,ids]
            assert np.count_nonzero(elicited[u])==16
            archives[1,j]=elicited[u]
        def score(arm,subset):
            a=archives[arm,list(subset)]
            scores=(mu0*(n0+12)+a.sum(0))/(n0+12+(a>0).sum(0))
            return np.array(decide(scores))
        full=np.array([[score(arm,t) for t in triples] for arm in (0,1)])
        arm_values.append(full.mean(1))
        truth=full[1].mean(0)-full[0].mean(0)
        estimates=[]
        for assignment in alloc:
            pos=set(assignment);neg=set(range(8))-pos
            estimates.append(full[1,[set(t)<=pos for t in triples]].mean(0)-
                             full[0,[set(t)<=neg for t in triples]].mean(0))
        estimates=np.array(estimates)
        design_err.append(np.max(abs(truth-estimates.mean(0))))
        allocation_sds.append(estimates[:,0].std())
        differences.append(truth.tolist())
        single.append(np.mean([[score(1,[j])[0]-score(0,[j])[0] for j in range(8)]]))
    assert max(design_err)<1e-12
    return dict(archive_users=len(old),donors=len(donors),target_users=len(target),test_pairs=len(y),
                mean_ratings_and_popularity={'no_update':base,'direct_private':private},
                mean_three_donor_values_selected_then_random=np.mean(arm_values,0).tolist(),
                mean_three_donor_random_minus_selected=np.mean(differences,0).tolist(),
                positive_star_panels=int(sum(a>0 for a,b in differences)),all_panel_differences=differences,
                three_times_single_donor_difference=3*float(np.mean(single)),
                mean_assignment_sd_in_star_units=float(np.mean(allocation_sds)),
                max_design_identity_error=float(max(design_err)),assignments_checked=len(alloc)*len(differences))
if __name__=='__main__':print(json.dumps(run(),indent=2))
