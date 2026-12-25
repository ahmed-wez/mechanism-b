"""Acquire a residual measurement method and audit task selection after observing it."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from scipy.stats import norm
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'cycle-456'))
from history import menu,edges,contexts,I,D,fit,base
X=contexts[::1];tau=.10;z=norm.ppf(1-tau/2)
V=edges[[2,4]]
def learn(F,old):
    W=fit(F,V)@V
    R=F-W@F;R=(R+R.T)/2
    var=np.einsum('ij,jk,ik->i',X,R,X)
    valid=var>1e-9
    ans=[]
    for i,v in enumerate(menu):
        var_v=v@R@v
        if var_v<1e-9:continue
        beta=(X@R@v)/np.sqrt(var_v)
        corr=np.divide(abs(beta),np.sqrt(np.maximum(var,1e-12)),out=np.zeros_like(var),where=valid)
        # A single standardized innovation predicts the largest conditional escape
        # on some signed context. Find its most strongly exposed direction.
        # Integrate the largest conditional failure probability over future reads.
        # Only |innovation| matters for two-sided intervals.
        e=norm.ppf(.5+.5*(np.arange(512)+.5)/512)[:,None]
        rho=np.clip(corr[valid],0,1);q=np.maximum(np.sqrt(1-rho**2),1e-7)
        shift=e*rho
        risk=ndtr((-z-shift)/q)+ndtr((shift-z)/q)
        ans.append((round(risk.max(1).mean(),10),round(np.mean(beta**2),10),i))
    select=max(ans,key=lambda rec:rec[1])[2] if old=='prediction' else (max(ans)[2] if old is None else old)
    v=menu[select]
    return dict(v=select,W=W.tolist(),post=(fit(F,np.vstack([V,v]))@np.vstack([V,v])).tolist(),
                var=var.tolist(),postvar=np.maximum(var-(X@R@v)**2/(v@R@v),0).tolist(),
                slope=((X@R@v)/np.sqrt(v@R@v)).tolist(),vv=float(v@R@v))
def replay(theta,image,use_prior=False):
    W=np.array(image['W']);m=theta@W.T@X.T
    post=theta@np.array(image['post']).T@X.T
    v=menu[image['v']]
    e=((theta-theta@W.T)@v)/np.sqrt(image['vv'])
    sd=np.sqrt(np.maximum(image['var'],1e-12));newsd=np.sqrt(np.maximum(image['postvar'],0))
    # Conditional probability of escaping the OLD interval for each context.
    shift=e[:,None]*image['slope'];sc=np.maximum(newsd,1e-7)
    risk=ndtr((-z*sd-shift)/sc)+ndtr((shift-z*sd)/sc)
    valid=(sd>1e-5)
    risk[:,~valid]=-1
    # Discourage floating-point selection of exact +/- duplicates with identical loss.
    idx=risk.round(12).argmax(axis=1);r=np.arange(len(e))
    if use_prior:idx=np.abs(m[:,valid]).argmax(1);idx=np.flatnonzero(valid)[idx]
    truth=theta@X.T
    def residual(mu,sigma):
        den=np.maximum(sigma,1e-7)
        return np.abs(truth-mu)/den
    olderr=residual(m,sd);newerr=residual(post,newsd)
    # Learner cannot inspect truth before selecting the query.
    return dict(old=olderr[r,idx],new=newerr[r,idx],maxold=olderr.max(1),
        maxnew=newerr.max(1),mse_old=((truth-m)**2).mean(1),mse_new=((truth-post)**2).mean(1),
        target=truth[r,idx]+base[-1]*X[idx,-1],physical=truth[r,idx],
        predicted=post[r,idx]+base[-1]*X[idx,-1],private_pred=post[r,idx])
def quant(a):
    k=int(np.ceil((len(a)+1)*(1-tau)))
    return np.partition(a,k-1)[k-1]
def run():
    d=np.random.default_rng(501).normal(size=(D,2));d[-1]*=2
    C0=d@d.T+.12*I;out=[];method=None
    for family,C,seed in [('parent',C0,4581),('shifted',np.roll(C0,2,(0,1)),4582)]:
        rng=np.random.default_rng(seed);p=rng.multivariate_normal(np.zeros(D),C,32)
        cal=rng.multivariate_normal(np.zeros(D),C,255);test=rng.multivariate_normal(np.zeros(D),C,4096)
        for name,F,fixed in [('fitted',p.T@p/len(p),None),('oracle',C,None),('prediction',p.T@p/len(p),'prediction')]+(
            [('inherited_probe',p.T@p/len(p),method),('frozen_parent',p.T@p/len(p),method)] if method is not None else []):
            img=learn(F,fixed)
            if family=='parent' and name=='fitted':method=img['v']
            if name=='frozen_parent':
                with np.load(HERE/'parent-fitted.npz') as archive:
                    img={key:archive[key].tolist() for key in archive.files}
            img=json.loads(json.dumps(img))
            np.savez(HERE/f'{family}-{name}.npz',**img)
            with np.load(HERE/f'{family}-{name}.npz') as archive:
                img={key:archive[key].tolist() for key in archive.files}
            if family=='parent' and name=='fitted':method=img['v']
            a=replay(cal,img);b=replay(test,img);prior=replay(test,img,True)
            record=dict(family=family,method=name,probe=menu[img['v']].tolist(),
                old_before=float(np.mean(prior['old']>z)),old_after=float(np.mean(b['old']>z)),
                new_after=float(np.mean(b['new']>z)),
                mse=[np.mean(b['mse_old']),np.mean(b['mse_new'])])
            for kind in ('new','maxnew'):
                threshold=quant(a[kind]);record[kind]=dict(threshold=threshold,miss=float(np.mean(b[kind]>threshold)))
            H=np.sign(b['predicted']);P=np.sign(b['private_pred'])
            record['choice']=dict(private_gain=float(np.mean((P-H)*b['physical'])),
                    mandate_difference=float(np.mean((P-H)*b['target'])))
            out.append(record)
    print(json.dumps(out,indent=2));(HERE/'results.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':run()
