"""Synthesize bounded aggregate experiments that measure the missing cross moments."""
import json
from sweep import scenes,device,ROOT,np

def channel(a,m,mode):
    return .38+1.7*np.minimum((a-m)**2,.09) if mode=='square' else .79+.8*np.minimum(abs(a-m),.26)

def learn(mode):
    ref=np.linspace(-.9,.9,181)
    offsets=np.unique(np.r_[np.arange(1,25)*.05,np.arange(1,5)*.26])
    H=channel(offsets[None,:],ref[:,None],mode)-channel(-offsets[None,:],ref[:,None],mode)
    chosen=[]
    for _ in range(16):
        options=[]
        for k in range(len(offsets)):
            if k in chosen:continue
            idx=chosen+[k];W=np.linalg.lstsq(H[:,idx],ref,rcond=1e-10)[0]
            options.append((max(abs(H[:,idx]@W-ref)),k,W))
        err,k,W=min(options,key=lambda v:v[0]);chosen.append(k)
        if err<1e-8:break
    a=offsets[chosen];width=.3 if mode=='square' else .26
    # Certify the continuous error by inspecting each piece of the known physical response.
    knots=np.unique(np.clip(np.r_[[-.9,.9],a-width,a,a+width,-a-width,-a,-a+width],-.9,.9))
    def error(m):return float((channel(a,m,mode)-channel(-a,m,mode))@W-m)
    worst=max(abs(error(m)) for m in knots)
    for l,r in zip(knots,knots[1:]):
        el,em,er=map(error,[l,(l+r)/2,r])
        c=2*(el+er-2*em);b=er-el-c
        if abs(c)>1e-14 and 0<-b/(2*c)<1:
            worst=max(worst,abs(el-b*b/(4*c)))
    return a,W,worst

def apply(seed,mode,changed=False):
    a,W,eps=learn(mode)
    x,_=device(seed,True,True)
    p,m,t,person=scenes(seed,1024);base=(p+m)/2
    _,s,v=np.linalg.svd(x[0]-x[1],full_matrices=False)
    X=x@v[s<1e-10].T;Z=X.reshape(-1,X.shape[-1])
    _,s,v=np.linalg.svd(Z,full_matrices=False);Z=X@(v.T*(np.sqrt(p.size)/s))
    features=Z.reshape(-1,Z.shape[-1]);old_target=person.ravel();u=base.ravel()
    # Post-reading recalibration is neither in the archived features nor in the reset transcript.
    target=.72*old_target+.16*np.tanh(4*p.ravel()) if changed else old_target
    # Only scalar means of actual outputs for the two programmed batches enter moments.
    moments=[];errors=[];bits=10;Q=2**bits-1
    for f in features.T:
        D=max(abs(f));index=np.rint((f/D+1)*Q/2).astype(int)
        estimate=0.
        for j in range(bits):
            sign=np.where((index>>j)&1,1.,-1.)
            positive=channel(sign[:,None]*a,target[:,None],mode).mean(0)
            negative=channel(-sign[:,None]*a,target[:,None],mode).mean(0)
            estimate+=D*2**j/Q*((positive-negative)@W)
        moments.append(estimate)
        errors.append(eps*(abs(f).mean()+D/Q)+.9*D/Q)
    G=features.T@features/len(u);gradient=2*(u@features/len(u)-moments)
    rng=np.random.default_rng(seed+50)
    def random_edits(n):
        z=rng.normal(size=(n,len(gradient)));return z/np.linalg.norm(z,axis=1)[:,None]*rng.uniform(.02,.25,(n,1))
    random_edits(4);edits=random_edits(128)
    pred=edits@gradient+np.sum((edits@G)*edits,axis=1)
    bounds=2*abs(edits)@np.array(errors)
    action=u[:,None]+features@edits.T
    actual=((action-target[:,None])**2).mean(0)-np.mean((u-target)**2)
    assert np.all(abs(pred-actual)<=bounds+1e-9)
    private=((action-t.ravel()[:,None])**2).mean(0)
    feasible=np.flatnonzero(pred+bounds<0)
    viable=feasible[private[feasible]<np.mean((u-t.ravel())**2)]
    best=private.argmin()
    return dict(offsets=a.tolist(),weights=W.tolist(),standard_error_bound=eps,max_command=float(max(a)),
        aggregate_reads=2*len(a)*bits*len(moments),max_error=float(max(abs(pred-actual))),
        certified_signs=int(sum(abs(pred)>bounds)),wrong_signs=int(sum(np.sign(pred)!=np.sign(actual))),
        founder_best_excess=float(actual[best]),certified_pareto_improvements=len(viable),
        action_only_wrong=int(sum(np.sign(np.mean(action**2-u[:,None]**2,axis=0))!=np.sign(actual))),
        old_target_max_error=float(max(abs(np.mean((action-old_target[:,None])**2-(u-old_target)[:,None]**2,axis=0)-actual))),
        restoration_mean=float(np.mean(np.ceil(abs(u-target)/.3))))
if __name__=='__main__':
    out={mode+('_changed' if changed else ''):[apply(s,mode,changed) for s in (171000,172000,173000,174000)] for mode in ('square','absolute') for changed in (False,True)}
    (ROOT/'bounded.json').write_text(json.dumps(out,indent=2)+'\n')
    for k,rows in out.items():print(k,[(r['certified_signs'],r['wrong_signs'],r['max_error'],r['aggregate_reads'],r['certified_pareto_improvements']) for r in rows])
