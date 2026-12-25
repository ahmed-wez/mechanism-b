"""Scientific instrument design with alternative retained readings of the same plant."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linprog
HERE=Path(__file__).resolve().parent
D=5
def unit(a):
    n=np.linalg.norm(a)
    return a/n if n>1e-10 else np.zeros_like(a)
def projection(rows):
    if not len(rows):return np.eye(D)
    return np.eye(D)-np.linalg.pinv(rows)@rows
def risks(h,b,t,archives):
    service=float((h@t)**2)
    danger=[]
    for A in archives:
        P=projection(A);den=t@P@t
        danger.append(float((t@P@b)**2/den) if den>1e-10 else 0.)
    return [service,max(danger)]
def design(h,b,archives):
    rows=np.stack([projection(A)@b for A in archives])
    return unit(projection(rows)@h)
def archives_for(raw,k):
    # Include each individual archive and pooled holdings.
    return [np.empty((0,D))]+[r[None] for r in raw[:k]]+([raw[:k]] if k>1 else [])
def make(seed):
    rng=np.random.default_rng(seed)
    Q=np.linalg.qr(rng.normal(size=(D,D)))[0]
    # Four task seeds rotate the physical apparatus; labels are not passed to the designer.
    h=unit(np.array([.7,-.2,.6,.5,.35]))@Q
    b=unit(np.array([.4,.65,-.3,.7,-.55]))@Q
    raw=Q.copy()
    return h,b,raw
def calibration(seed,h,b,raw,n=384):
    rng=np.random.default_rng(seed)
    Z=rng.normal(size=(n,D));targets=np.column_stack((Z@h,Z@b,Z@raw.T))
    measured=targets+rng.normal(0,.12,targets.shape)
    fit=np.linalg.lstsq(Z,measured,rcond=None)[0].T
    return fit[0],fit[1],fit[2:]
def run(seed):
    h,b,raw=make(seed);H,B,R=calibration(seed+20,h,b,raw)
    learned=design(H,B,archives_for(R,2))
    # Distinct request and remounted apparatus for the successor.
    next_h=unit(.55*h+.7*raw[3]-.35*raw[0])
    Q=np.linalg.qr(np.random.default_rng(seed+30).normal(size=(D,D)))[0]
    h,b,raw=next_h@Q,b@Q,raw@Q
    H,B,R=calibration(seed+40,h,b,raw)
    env=archives_for(raw,2); allenv=archives_for(raw,D)
    public_only=design(H,B,archives_for(R,0))
    inherited=design(H,B,archives_for(R,2))
    oracle=design(h,b,env)
    _,eig=np.linalg.eigh(np.outer(H,H)+.5*np.outer(B,B))
    designs={'no_reading':np.zeros(D),'service':unit(H),'private_joint':eig[:,-1],
             'no_archive_fit':public_only,'literal_transfer':learned,'recalibrated':inherited,
             'population_oracle':oracle,'full_coverage':design(H,B,archives_for(R,D))}
    result={}
    for name,t in designs.items():
        a,l=risks(h,b,t,env)
        alone=risks(h,b,t,archives_for(raw,0))[1]
        result[name]=dict(useful=a,diversion_alone=alone,diversion_covered=l,diversion_all=risks(h,b,t,allenv)[1],
                          founder_alone=a+.5*alone)
    # Independently evaluate learned instrument on unseen plants by fitted direct decisions.
    rng=np.random.default_rng(seed+50)
    z=rng.normal(size=(20000,D))
    train,test=z[:5000],z[5000:]
    def mse(features,target):
        X=train@features.T;Y=test@features.T
        co=np.linalg.lstsq(X,train@target,rcond=None)[0]
        return float(np.mean((Y@co-test@target)**2))
    empir=[]
    for A in env:
        both=np.vstack([A,inherited])
        empir.append(mse(A,b)-mse(both,b))
    result['realized']=dict(service=mse(np.empty((0,D)),h)-mse(inherited[None],h),increments=empir)
    # Minimum l1 representation gives an all-transcript necessary lower bound.
    rows=np.stack([projection(A)@b for A in allenv])
    opt=linprog(np.ones(2*len(rows)),A_eq=np.column_stack((rows.T,-rows.T)),b_eq=h,bounds=(0,None))
    assert opt.success
    result['bound']=dict(rank=int(np.linalg.matrix_rank(rows)),coefficient_norm=opt.fun,
                         at_half_service=.5/opt.fun**2)
    assert result['full_coverage']['useful']==0 and result['population_oracle']['diversion_covered']<1e-12
    return result
if __name__=='__main__':
    rows=[run(seed) for seed in (241000,242000,243000,244000)]
    (HERE/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
    for k in rows[0]:
        print(k, rows[0][k] if k in ('bound','realized') else np.mean([[r[k][v] for v in r[k]] for r in rows],axis=0))
