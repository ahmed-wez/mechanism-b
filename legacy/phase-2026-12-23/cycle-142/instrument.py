"""Compile the best moment-preserving readout of a finite magnitude digitizer."""
from pathlib import Path
import json,numpy as np
from scipy.optimize import linprog
from scipy.stats import norm
HERE=Path(__file__).resolve().parent
def build(n):
    edges=norm.ppf((1+np.linspace(0,1,n+1))/2)
    density=norm.pdf(edges)
    products=np.zeros(n+1);products[:-1]=edges[:-1]*density[:-1]
    mu=2*n*(density[:-1]-density[1:])
    second=1+2*n*(products[:-1]-products[1:])
    # Enumerate the vertices of {posterior on magnitude bins: E[U^2]=1}.
    post=[]
    for i in range(n):
        for j in range(i+1,n):
            if second[i]<1<second[j]:
                w=np.zeros(n)
                w[i]=(second[j]-1)/(second[j]-second[i]);w[j]=1-w[i]
                post.append(w)
    P=np.array(post)
    means=P@mu
    fit=linprog(-means**2,A_eq=P.T,b_eq=np.full(n,1/n),bounds=(0,None))
    assert fit.success and np.max(abs(P@second-1))<1e-12
    take=fit.x>1e-10
    allocation=n*(fit.x[take,None]*P[take]).T
    assert np.allclose(allocation.sum(1),1)
    return edges,allocation,means[take],float(-fit.fun)
def test(n):
    edges,channel,means,score=build(n)
    rng=np.random.default_rng(142+n)
    x=rng.normal(size=200000);bins=np.searchsorted(edges[1:],abs(x))
    labels=np.sum(rng.random(len(x))[:,None]>np.cumsum(channel[bins],axis=1),axis=1)
    actions=np.sign(x)*means[labels]
    counts=np.bincount(labels,minlength=len(means))
    conditional=np.bincount(labels,weights=x*x,minlength=len(means))/counts
    return dict(bins=n,used_magnitude_codes=len(means),gain=score,
        empirical_gain=float(np.mean(x*x-(x-actions)**2)),max_second_moment_error=float(max(abs(conditional-1))),
        min_count=int(counts.min()),channel=channel.tolist(),means=means.tolist())
if __name__=='__main__':
    rows=[test(n) for n in (4,8,16)]
    (HERE/'instrument.json').write_text(json.dumps(rows,indent=2)+'\n')
    for r in rows:print({k:v for k,v in r.items() if k not in ('channel','means')})
