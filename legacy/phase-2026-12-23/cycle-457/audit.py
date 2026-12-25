"""Check conditional gains by integrating the conditional private payoff on both half-lines."""
import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
from math import sqrt,pi,exp
from agenda import *
rows=json.loads((HERE/'results.json').read_text())
rng=np.random.default_rng(4579);err=0;delta=0
for r in rows:
    for ids,x in zip(r['actual'][0]['triples'],contexts):
        V=menu[ids]
        assert np.linalg.norm(x-V.T@np.linalg.lstsq(V.T,x,rcond=None)[0])<1e-10
        theta=rng.normal(size=D);C=rng.normal(size=(D,D));C=C@C.T+I
        raw=V@theta
        pred=raw@np.linalg.solve(V@C@V.T,V@C@x)
        assert abs(pred-theta@x)<1e-10
        m,b=rng.normal(size=2);f,g=rng.uniform(.05,3,2);sd=sqrt(f+g)
        def integrand(z):return (b+f*z/sd)*exp(-z*z/2)/sqrt(2*pi)
        direct=quad(integrand,-m/sd,np.inf)[0]-quad(integrand,-np.inf,-m/sd)[0]
        closed=b*(2*ndtr(m/sd)-1)+sqrt(2/pi)*f/sd*exp(-.5*(m/sd)**2)
        err=max(err,abs(direct-closed))
assert err<1e-10
print('128 conditional integration checks; maximum error',err)
