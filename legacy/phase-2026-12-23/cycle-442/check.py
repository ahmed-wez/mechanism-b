"""Independent hitting probabilities under the actual positive law, via two ODE segments."""
import numpy as np
from scipy.linalg import expm
from access import limit

def exit_value(b,lam,left,right):
    # Propagate value and derivative through both intervals; match C1 at zero.
    def step(mu,k):
        return expm(b*np.array([[0,1],[2*k,-2*mu]]))
    L=step(1-lam/2,lam);R=step(1+lam/2,0)
    M=R@L
    slope=(right-M[0,0]*left)/M[0,1]
    return (L@np.array([left,slope]))[0]
for lam in (.5,1.,2.):
    for b in (.2,.8,1.4):
        r=np.exp(-2*b)
        survival=(2+lam)*(1+r)/(2*(1+lam+r**(1+lam/2)))
        err=survival*r/(1+r)
        assert abs(exit_value(b,lam,1,1)-survival)<1e-10
        assert abs(exit_value(b,lam,1,0)-err)<1e-10
print('9 actual-law exit systems matched survival and sign-error formulas')
