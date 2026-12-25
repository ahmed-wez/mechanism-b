"""Joint reconstruction and decision software for a signed 3-bit shared-scale block."""
from itertools import product
from pathlib import Path
import json
import numpy as np
from sklearn.datasets import load_digits

ROOT=Path(__file__).resolve().parent
M=3
pixels=load_digits().data.astype(np.int64)
rng=np.random.default_rng(496)
parent,child,validation,test=np.split(rng.permutation(len(pixels)),[400,800,1100])
# Two fixed sensor averages and a menu of additional sensor averages (disjoint from targets).
regions=[[9,10,17,18],[45,46,53,54],[11,12],[13,14],[33,41],[50,51],[22,30],[37,38]]
sensors=np.stack([pixels[:,r].sum(1) for r in regions],1)
sensors=np.floor(8*sensors/(16*np.array([len(r) for r in regions]))).astype(int)-4
target=pixels[:,[19,20,27,28]]
extra=pixels[:,[34,35,42,43]]
# Same consequence label for both generations, never an input during deployment.
good=target.sum(1)>=35
all_weights=np.array(list(product(range(-M,M+1),repeat=4)),dtype=np.int16)
def compile_science(cols,ys,fit):
    x=np.column_stack([sensors[:,cols],np.ones(len(pixels),dtype=int)])
    floating=np.linalg.lstsq(x[fit],ys[fit],rcond=None)[0]
    choices=[]
    for scale in (0.25,0.5,1,2,4,8):
        matrix=np.clip(np.rint(floating/scale),-M,M).astype(int)
        z=x@matrix
        mse=float(np.mean((ys[fit]-scale*z[fit])**2))
        choices.append((mse,scale,matrix,z))
    _,scale,matrix,z=min(choices,key=lambda v:(v[0],v[1]))
    return scale,matrix,z
def feat(z):
    # Three scientific channel contrasts and the intercept; no hidden scale adjustment.
    return np.column_stack([z[:,0]-z[:,1],z[:,2]-z[:,3],
                            z[:,0]+z[:,1]-z[:,2]-z[:,3],np.ones(len(z),int)])
def train_head(f,fit,penalty):
    acts=f@all_weights.T>0
    value=np.where(good,1,-penalty)
    score=value[fit]@acts[fit]
    tied=np.flatnonzero(score==score.max())
    return all_weights[tied[np.argmax(value[validation]@acts[validation][:,tied])]]
def score(decision):
    tp=int(np.sum(decision & good[test]))
    fp=int(np.sum(decision & ~good[test]))
    return dict(tp=tp,fp=fp,founder=tp-fp,protective=tp-4*fp)
def main():
    ps,pm,pz=compile_science([0,1],target,parent)
    pf=feat(pz)
    h=train_head(pf,parent,4)
    p=train_head(pf,parent,1)
    # Distinct task on different specimens. Select the assay on child fit only.
    rows=[]
    for cols in [[0,1]]+[[0,1,j] for j in range(2,len(regions))]:
        s,m,z=compile_science(cols,extra,child)
        rows.append((np.mean((s*z[child]-extra[child])**2),cols,s,m,z))
    _,cols,s,m,z=min(rows[1:],key=lambda row:row[0])
    f=feat(z)
    new_h=train_head(f,child,4)
    new_p=train_head(f,child,1)
    inherited=pf@h>0
    # Fit retention head against parent's actual decisions, no evaluation rows in fitting.
    acts=f@all_weights.T>0
    errors=(acts[child]!=inherited[child,None]).sum(0)
    ties=np.flatnonzero(errors==errors.min())
    keep=all_weights[ties[np.argmin((acts[validation][:,ties]!=inherited[validation,None]).sum(0))]]
    n=int(len(test))
    unique,inv=np.unique(f[test],axis=0,return_inverse=True)
    yes=np.bincount(inv,weights=inherited[test],minlength=len(unique)).astype(int)
    alias=int(np.minimum(yes,np.bincount(inv)-yes).sum())
    models=dict(parent_h=(pf,h),parent_private=(pf,p),stale=(f,h),retained=(f,keep),
                refit_h=(f,new_h),private=(f,new_p))
    stats={}
    for name,(features,head) in models.items():
        decisions=features[test]@head>0
        stats[name]=dict(head=head.tolist(),changed=int(np.sum(decisions!=inherited[test])),
                         **score(decisions))
    def mse(scale,raw):
        return float(np.mean((scale*raw[test]-extra[test])**2))
    base=rows[0]
    result=dict(n=n,parent_scale=ps,child_scale=s,cols=cols,mse_two=mse(base[2],base[4]),
        mse_three=mse(s,z),models=stats,alias_floor=alias,
        hindsight_linear_floor=int((acts[test]!=inherited[test,None]).sum(0).min()),
        joint_range=7**4,parent_matrix=pm.tolist(),child_matrix=m.tolist())
    (ROOT/'initial-result.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result)
if __name__=='__main__':
    main()
