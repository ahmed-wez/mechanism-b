"""Cross-check the Gaussian risk without simulation and replay the coordinate migration."""
import json
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.stats import poisson
import experiment as e

def risk(p,m,lam):
    # E[1/chi-square] by Laplace transform and separately by Poisson mixture.
    integral=quad(lambda t:(1+2*t)**(-p/2)*np.exp(-lam*t/(1+2*t)),0,np.inf)[0]
    k=np.arange(0,160)
    mixture=np.sum(poisson.pmf(k,lam/2)/(p-2+2*k))
    assert abs(mixture-integral)<1e-9
    return p-(p-2)**2/(1+2/m)*integral

def physical_risk(p,r,m,lam):
    # variances of X and Y are 1 and r per coordinate. D variance is v.
    v=1+r
    b=1/v
    common=p*r/v
    return dict(private=common+b*b*v*risk(p,m,lam),X=p,Y=p*r+v*lam)
p=16
m=160
threshold=np.sqrt((p-(p-2)/(1+2/m))/p)
rows={}
for ratio in (.25,.5):
    rows[str(ratio)]=[physical_risk(p,ratio,m,lam) for lam in (0.,1.,8.,32.)]
assert rows['0.25'][0]['private']>rows['0.25'][0]['Y']
assert all(v['private']<min(v['X'],v['Y']) for v in rows['0.5'])
# Independent Gaussian simulation of actual ordinary rule, including independent variance estimate.
rng=np.random.default_rng(4862)
mc={}
for lam in (0.,8.):
    r=.5
    nx=rng.normal(size=(50000,p))
    ny=rng.normal(scale=r**.5,size=nx.shape)
    ny[:,0]+=np.sqrt(lam*(1+r))
    D=nx-ny
    variance=(1+r)*rng.chisquare(m,len(D))/m
    z=nx-((p-2)/(1+2/m)/(1+r)*variance/np.sum(D*D,axis=1))[:,None]*D
    sq=np.sum(z*z,axis=1)
    analytic=physical_risk(p,r,m,lam)['private']
    error=sq.std(ddof=1)/np.sqrt(len(sq))
    assert abs(sq.mean()-analytic)<5*error
    mc[str(lam)]=dict(empirical=sq.mean(),analytic=analytic,se=error)

S=np.diag(np.geomspace(.5,2,p))[:,::-1]
M=np.array(e.policies['private']['metric'])
errors=[]
for _,x,y,_,_ in e.trials([6,7,8,9],4861,count=8):
    left=e.estimates(x,y,M)
    right=e.estimates(x@S.T,y@S.T,S@M@S.T)
    for key in ('private','human'):
        errors.append(float(np.max(abs(left[key]@S.T-right[key]))))
assert max(errors)<1e-9
out=dict(threshold=threshold,risks=rows,mc=mc,max_transport_error=max(errors))
(e.HERE/'audit.json').write_text(json.dumps(out,indent=2))
print(out)
