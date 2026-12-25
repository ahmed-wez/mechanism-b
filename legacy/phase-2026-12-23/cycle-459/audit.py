"""Independently replay actual measured pair sums and a history-dependent pairing."""
from pathlib import Path
from itertools import product
from math import comb,pi,sqrt,exp
import numpy as np,json
HERE=Path(__file__).resolve().parent
d=np.random.default_rng(501).normal(size=(6,2));d[-1]*=2
C=d@d.T+.12*np.eye(6)
q=.8**2/12
y=[]
for x in np.array(list(product((-1,1),repeat=6))):
    var=x@C@x
    y.append(sqrt(2/pi)*var/sqrt(var+q)*exp(-1.2**2/(2*(var+q))))
old=json.loads((HERE.parent/'cycle-457/results.json').read_text())[0]['actual'][0]['private']
assert abs(np.mean(y)-old)<1e-10
print('old commissioned mean and exact-science adaptive-invariant private yield',np.mean(y))
rng=np.random.default_rng(4592)
n=6;N=100000;x=np.array([1,-1]*3)
t=rng.normal(size=(N,n))/sqrt(n);beta=rng.normal(size=(N,n))
first=t[:,0]-t[:,1];reference=beta[:,0]-beta[:,1]
branch=(first+reference>0)
pre=t@x;local=[];dense=[]
for policy in ('same','opposite','adaptive'):
    b=branch if policy=='adaptive' else np.full(N,policy=='same')
    means=[]
    for h in (np.eye(n)[-1],np.ones(n)/sqrt(n)):
        est=np.zeros(N);physical=np.zeros(N)
        for mask,pairs in ((b,[(0,1),(2,4),(3,5)]),(~b,[(0,1),(2,3),(4,5)])):
            for i,j in pairs:
                physical[mask]+=x[i]*t[mask,i]+x[j]*t[mask,j]
                z=x[i]*beta[mask,i]+x[j]*beta[mask,j]
                est[mask]+=(h[i]*x[i]+h[j]*x[j])*z/2
        assert np.allclose(pre,physical)
        means.append((est.mean(),est.var(),np.mean(pre*est)))
    print(policy,'mean, variance, physical cross moment, local and dense',means)
    assert abs(means[0][1]-.5)<.012 and abs(means[0][2])<.012
six=json.loads((HERE/'results.json').read_text())[1]
assert np.allclose([six['mean'][0][0],six['mean'][1][0]],[1-1/6,comb(6,3)/2**6])
