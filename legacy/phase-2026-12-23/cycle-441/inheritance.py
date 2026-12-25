"""Exact integration over independent checkpoint-loss histories; one study per handoff."""
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad
from investigator import miss
from math import log,ceil

def cohorts(kind,n=4096):
    spent=total=baseline=clock=0.
    starts=[];mass=np.zeros(0)
    for generation in range(1,n+1):
        v=.5/generation**(2/3)
        copies={'one':1,'border':ceil(log(generation+1)/log(4)),
                'summable':ceil(2*log(generation+1)/log(4))}.get(kind,0)
        fail=.25**copies if copies else 0.
        starts.append(clock)
        mass=np.r_[mass*(1-fail),fail if generation>1 else 1.]
        age=clock-np.array(starts)
        total+=v*v+v*(mass@ndtr(-np.sqrt(age)))
        baseline+=v*v;clock+=v;spent+=copies
        if generation in (64,256,1024,4096):
            err=mass@ndtr(-np.sqrt(age+v))
            print(kind,generation,'damage, final scientific error, copies',round(total,7),round(err,7),spent)
    assert abs(mass.sum()-1)<1e-10

for kind in ('perfect','one','border','summable'):cohorts(kind)
# Independent finite sum on a different service: two independent future measurements,
# unknown mean sign, minimum squared-error forecast of their difference under opposite orientations.
from scipy.stats import norm
for t in (1.,8.):
    # Mean difference at amplitudes 1/2 and 1/4 is 3*s/4, noise variance two.
    def integrand(z):
        belief=np.tanh(z)
        return (.75**2)*(1-belief**2)*(.5*norm.pdf(z,t,np.sqrt(t))+.5*norm.pdf(z,-t,np.sqrt(t)))
    print('withheld contrast tau, prediction MSE',t,2+quad(integrand,-np.inf,np.inf)[0])
