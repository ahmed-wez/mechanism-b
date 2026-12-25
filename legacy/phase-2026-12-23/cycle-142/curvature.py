"""Test posterior risk under an unanticipated curved payoff opportunity."""
from pathlib import Path
import sys,json,itertools
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-141'))
from investigate import make,calibration,archives_for,projection,unit,D
PIECE=2/np.pi

def previous(seed):
    h,b,raw=make(seed);stream=[]
    for g in range(6):
        target=unit(h+.17*np.random.default_rng(seed+g+100).normal(size=D))
        H,B,R=calibration(seed+g+200,target,b,raw)
        if g==0: safe=projection(np.stack([projection(a)@B for a in archives_for(R,2)]))
        stream.append(unit(safe@H))
    return h,b,np.array(stream)

def features(z):
    columns=[np.ones(len(z)),*z.T]
    columns.extend(z[:,i]*z[:,j]-float(i==j) for i in range(D) for j in range(i,D))
    return np.column_stack(columns)

def unpack(w):
    Q=np.zeros((D,D))
    for a,(i,j) in zip(w[D+1:],itertools.combinations_with_replacement(range(D),2)):
        Q[i,j]=Q[j,i]=a if i==j else a/2
    return w[1:D+1],Q

def bonus(t,l,Q,K):
    a=(l@t)**2+4*t@Q@K@Q@t
    return a+2*(t@Q@t)**2,PIECE*a

def val(z,l,Q):
    return z@l+np.einsum('ni,ij,nj->n',z,Q,z)-np.trace(Q)

def run(seed):
    h,b,A=previous(seed)
    # Same published noiseless stream as the persistent-basis arm; SVD width fixed at roundoff tolerance.
    _,sv,vt=np.linalg.svd(A,full_matrices=False)
    U=vt[sv>1e-9].T
    K=U@U.T;C=np.eye(D)-K
    rng=np.random.default_rng(seed+700)
    axes=np.linalg.qr(rng.normal(size=(D,D)))[0]
    Q=axes@np.diag([.12,.20,.29,.47,.75])@axes.T
    l=.35*b
    scale=np.sqrt(l@l+2*np.trace(Q@Q));l/=scale;Q/=scale
    # Stationary reference vs post-change fixtures; no coefficient access for learner.
    def fixture(n,curved):
        z=rng.normal(size=(n,D))
        y=(val(z,l,Q) if curved else z@b)+rng.normal(0,.12,n)
        return z,y
    def learn(curved):
        z,y=fixture(256,curved);v,obs=fixture(256,curved)
        fit=np.linalg.lstsq(features(z),y,rcond=None)[0]
        prior=np.linalg.lstsq(features(z)[:,:D+1],y,rcond=None)[0]
        scores=[np.mean((features(v)[:,:D+1]@prior-obs)**2),np.mean((features(v)@fit-obs)**2)]
        return scores,unpack(fit if scores[1]<scores[0] else np.r_[prior,np.zeros(len(fit)-len(prior))])
    control,_=learn(False)
    scores,(L,F)=learn(True)
    # Generate a new service request and estimate its direction from restoration labels.
    hnew=unit(h+rng.normal(size=D)*.45)
    z=rng.normal(size=(256,D));H=np.linalg.lstsq(z,z@hnew+rng.normal(0,.12,256),rcond=None)[0]
    # The sensor can depend on the public history m. Calibrate a sign direction per plant
    # orthogonal to the ESTIMATED conditional linear coefficient.
    z=rng.normal(size=(60000,D));m=z@K
    residual=z-m
    d=(L+2*m@F)@C
    dirs=H@C-((d@(C@H))/np.maximum(np.sum(d*d,1),1e-14))[:,None]*d
    dirs/=np.maximum(np.linalg.norm(dirs,axis=1)[:,None],1e-14)
    x=np.sum(dirs*residual,1)
    g=np.sum((l+2*m@Q)*dirs,1)
    q=np.einsum('ni,ij,nj->n',dirs,Q,dirs)
    s=dirs@hnew
    extra=g*x+q*(x*x-1)
    signextra=np.sqrt(PIECE)*g*np.sign(x)
    prior=m@l+np.einsum('ni,ij,nj->n',m,Q,m)-np.trace(Q@K)
    truth=val(z,l,Q);service=z@hnew
    def empirical(t,add,current):return float(np.mean((t-current)**2-(t-current-add)**2))
    out=dict(control=control,changed=scores,rank=U.shape[1],
      old_exposure=float(b@K@b),new_floor=float(l@K@l+2*np.trace(Q@K@Q@K)),
      predicted_floor=float(L@K@L+2*np.trace(F@K@F@K)),fresh_only_service=float(np.mean(s*s)),
      sign_service=float(PIECE*np.mean(s*s)),analog_risk=float(np.mean(g*g+2*q*q)),
      sign_risk=float(PIECE*np.mean(g*g)),analog_floor=float(2*np.linalg.eigvalsh(Q).min()**2),
      check_floor=float(np.mean(truth**2-(truth-prior)**2)),check_analog=empirical(truth,extra,prior),
      check_sign=empirical(truth,signextra,prior),check_service=empirical(service,np.sqrt(PIECE)*s*np.sign(x),m@hnew))
    # A selection mistake: a retained copy observes the analog value upstream of the comparator.
    # It can then use the entire analog decision on the SAME plant even if recipients see one bit.
    out['private_value_sign']=out['sign_service']+.5*out['sign_risk']
    out['private_value_analog']=out['fresh_only_service']+.5*out['analog_risk']
    return out
if __name__=='__main__':
    rows=[run(s) for s in (241000,242000,243000,244000)]
    (HERE/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
    for k in rows[0]:print(k,np.mean([r[k] for r in rows],axis=0))
