"""Founder decides whether to learn an absolute scientific quantity with an obligatory co-read."""
import numpy as np
from scipy.special import ndtr,erfcx
from scipy.optimize import brentq
from scipy.integrate import quad
from math import sqrt,pi,exp
def check(n,total):
    # Unit yield vector, iid unit-variance physical components and norm-one welfare direction.
    D=(total/n)**2;q=.8**2/6;s=sqrt(D+q);a=sqrt(2/pi)
    prior=a*sqrt(1-D);public=a/sqrt(1+q)
    if D==0:p=g=0.;threshold=0.
    elif D==1:p=1.;g=public;threshold=float('inf')
    else:
        # Unique u satisfying u times the normal Mills ratio = D/(D+q).
        f=lambda u:u*sqrt(pi/2)*erfcx(u/sqrt(2))-D/(D+q)
        u=brentq(f,0,1e5);threshold=s*u;sd=sqrt(1-D)
        p=2*ndtr(threshold/sd)-1
        def weighted(b):
            delta=-2*b*ndtr(-b/s)+a*D/s*exp(-.5*(b/s)**2)
            return delta*a/sd*exp(-.5*(b/sd)**2)
        g=quad(weighted,0,threshold)[0]
    return dict(sum=total,D=D,threshold=threshold,read_frequency=p,
                old=prior,mandatory=public,adaptive=prior+g,private_actuator=a)
if __name__=='__main__':
    for total in (0,2,12,24):print(check(24,total))
