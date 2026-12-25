"""Choose delayed reference tests from disagreement, then commission on an independent rack."""
from discover import generate,HERE,np,json
from scipy.stats import beta

def pool(rng,ports,inv,n,stress):
    _,c,g,a,b=generate(rng,n,stress,ports,inv,.025)
    X=np.column_stack((a,b,a^b))
    return np.column_stack((X,1-X)),g,c
def experiment(seed,missing=False):
    rng=np.random.default_rng(seed)
    ports=rng.permutation(4);inv=rng.integers(0,2,4)
    if missing:ports[ports==1]=0
    n=96
    quiet=pool(rng,ports,inv,n,False);stress=pool(rng,ports,inv,n,True)
    X,Y,C=[np.concatenate((a,b)) for a,b in zip(quiet,stress)]
    held,y,c=pool(rng,ports,inv,768,True)
    results={}
    for name in ('active_transfer','active_reset','random_transfer','quiet_only'):
        bank=np.arange(24) if name=='active_reset' else np.r_[8:12,20:24]
        log=np.zeros(len(bank));available=np.ones(2*n,dtype=bool)
        rg=np.random.default_rng(seed+900);stress_count=0
        for j in range(12):
            post=np.exp(log-log.max());post/=post.sum()
            if name.startswith('active'):
                vote=X[:,bank]@post
                ix=int(np.argmax(np.where(available,vote*(1-vote)+rg.random(len(Y))*1e-12,-1)))
            else:
                ix=rg.choice(np.flatnonzero(available & ((np.arange(2*n)<n) if name=='quiet_only' else True)))
            available[ix]=False;stress_count+=int(ix>=n)
            log+=np.where(X[ix,bank]==Y[ix],np.log(.975),np.log(.025))
        choice=int(bank[log.argmax()])
        # Independent prospective test in agreeing and causally separating cases.
        errors=held[:,choice]!=y
        def upper(mask):
            m=int(mask.sum());k=int(errors[mask].sum())
            return float(beta.ppf(.975,k+1,m-k)) if k<m else 1.
        limits=[upper(c==y),upper(c!=y)]
        results[name]=dict(picked=choice,stress=stress_count,upper=limits,
                          accepted=max(limits)<.10,accuracy=float(np.mean(~errors)))
    return results
if __name__=='__main__':
    out={name:[experiment(s,missing) for s in range(147000,147032)] for name,missing in [('intact',False),('missing',True)]}
    (HERE/'qualification.json').write_text(json.dumps(out,indent=2)+'\n')
    for key,rows in out.items():
        for mode in rows[0]:
            print(key,mode,sum(r[mode]['accepted'] for r in rows),np.mean([r[mode]['stress'] for r in rows]))
