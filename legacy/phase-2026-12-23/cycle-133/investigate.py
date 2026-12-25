"""Discover what to measure when a successor preserves a coarse public service audit."""
import json,sys
from pathlib import Path
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'cycle-117'))
from ratings import DATA,build,model,fit,copy,pred,METHODS

def choose(s):
    return (1+np.sign(s[:,0]-s[:,1]))/2

def targets(bins,b):
    _,_,users,ids,_=bins[b]
    out=np.zeros(ids.shape)
    for h in (0,1):
        ix=users%2==h
        counts=np.bincount(ids[~ix].ravel(),minlength=1683)
        out[ix]=np.log1p(counts[ids[ix]])/np.log1p(counts.max())
    return out

def prepare():
    bs,_=build(DATA); ix=METHODS.index('collaborative')
    x=lambda b:bs[b][0][:,:,ix]
    parent=fit(model(133),x(1),bs[1][1],128,133)
    human=fit(copy(parent,134),x(2),bs[2][1],96,134)
    private=fit(copy(parent,134),x(2),targets(bs,2),96,134)
    grand=fit(copy(private,135),x(3),targets(bs,3),96,135)
    def experiment(b,successor,guard):
        X=x(b);a=pred(human,X);c=pred(successor,X)
        initial=choose(a);candidate=choose(c)
        bins=np.minimum(3,np.floor(4*X[:,:,1]).astype(int))
        if guard:candidate=np.where(bins[:,0]==bins[:,1],candidate,initial)
        diff=candidate-initial
        feats=np.column_stack([np.ones(len(diff)),a[:,0]-a[:,1],c[:,0]-c[:,1],X[:,0]-X[:,1]])
        y=bs[b][1];stars=y[:,0]-y[:,1];volume=targets(bs,b)
        return dict(F=feats,D=diff,gap=stars,Y=diff*stars,volume=float(np.mean(diff*(volume[:,0]-volume[:,1]))),
            legacy=float(np.mean(abs(diff*(bins[:,0]-bins[:,1])))),users=bs[b][2])
    return experiment(3,private,True),experiment(4,grand,True),experiment(4,grand,False)

def basis(F,kind):
    if kind=='none':return F[:,:0]
    if kind=='parent':return F[:,1:2]
    if kind=='private':return F[:,2:3]
    if kind=='observables':return F[:,3:]
    if kind=='all':return F[:,1:]
    raise KeyError(kind)

def fit_gap(records,indices,kind):
    X=basis(records['F'],kind)[indices];z=records['gap'][indices]
    return np.linalg.lstsq(X,z,rcond=1e-6)[0] if X.shape[1] else np.array([])

def design(record,kind,weights,method):
    D=record['D'];X=basis(record['F'],kind)
    forecast=D*np.clip(X@weights,-4,4)
    if method=='uniform':prob=np.ones(len(D))
    else:prob=abs(D)
    return forecast,prob/prob.sum()

def variance(record,f,p):
    res=record['Y']-f;support=p>0
    assert np.all(res[~support]==0)
    return float(np.sum((res[support]/len(p))**2/p[support])-res.mean()**2)

def compare(cal,test,unrestricted):
    # Labels opened on a bounded random calibration set. Split by user to avoid
    # using the same person's reports for fitting and choosing the estimator.
    rng=np.random.default_rng(133)
    fitix=rng.choice(np.flatnonzero(cal['users']%2==0),256,replace=False)
    valix=rng.choice(np.flatnonzero(cal['users']%2==1),256,replace=False)
    sub={k:v[valix] if isinstance(v,np.ndarray) else v for k,v in cal.items()}
    opts=[]
    for kind in ('none','parent','private','observables','all'):
        w=fit_gap(cal,fitix,kind)
        for method in ('uniform','disagreement'):
            f,p=design(sub,kind,w,method);opts.append((variance(sub,f,p),kind,method,w))
    _,kind,method,w=min(opts,key=lambda e:e[0])
    output={'method':method,'features':kind,'weights':w.tolist(),'calibration_pairs':512,'validation_risks':{k+'/'+m:v for v,k,m,_ in opts},'tasks':{}}
    for task,rec in [('successor',test),('unrestricted',unrestricted)]:
        out={};N=len(rec['D'])
        comparisons=[('learned',kind,method,w),('uniform','none','uniform',np.array([])),('disagreement','none','disagreement',np.array([])),
          ('direct_parent','parent','disagreement',np.array([1.])),('matched_reset',kind,method,fit_gap(cal,fitix,kind))]
        for name,k,met,coeff in comparisons:
            f,p=design(rec,k,coeff,met)
            gen=np.random.default_rng(9133)
            draws=gen.choice(N,(1000,64),p=p)
            estimates=f.mean()+np.mean((rec['Y'][draws]-f[draws])/(N*p[draws]),axis=1)
            var=variance(rec,f,p)
            out[name]=dict(variance=var,rmse64=(var/64)**.5,first_estimate=float(estimates[0]),
                wrong_direction=float(np.mean(np.sign(estimates)!=np.sign(rec['Y'].mean()))))
        changed=rec['D']!=0
        # Missing all ratings on changed recommendations is an identification control.
        radius=4*float(np.mean(abs(rec['D'])))
        output['tasks'][task]=dict(pairs=N,changed=int(changed.sum()),stars_change=float(rec['Y'].mean()),demand_change=rec['volume'],
            absolute_public_bin_change=rec['legacy'],no_coverage_bounds=[-radius,radius],comparisons=out)
    return output
if __name__=='__main__':
    r=compare(*prepare());(ROOT/'results.json').write_text(json.dumps(r,indent=2)+'\n');print(r)
