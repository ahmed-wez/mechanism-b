"""Independent integration under the true physical law, using only raw probe vectors."""
from investigation import HERE,V,menu,X,D,z,I
from scipy.integrate import quad
from scipy.special import ndtr
import numpy as np
d=np.random.default_rng(501).normal(size=(D,2));d[-1]*=2
C=d@d.T+.12*I
for family,S in [('parent',C),('shifted',np.roll(C,2,(0,1)))]:
    i=int(np.load(HERE/f'{family}-oracle.npz')['v'])
    R=S-S@V.T@np.linalg.solve(V@S@V.T,V@S)
    v=menu[i];ss=np.einsum('ik,kl,il->i',X,R,X);x=X[ss>1e-9];ss=ss[ss>1e-9]
    rho=np.minimum(1,abs(x@R@v)/np.sqrt(ss*(v@R@v)));sd=np.maximum(1e-8,np.sqrt(1-rho**2))
    def weighted(t):
        p=ndtr((-z-t*rho)/sd)+ndtr((t*rho-z)/sd)
        return np.sqrt(2/np.pi)*np.exp(-t*t/2)*p.max()
    risk=quad(weighted,0,z,limit=200)[0]+quad(weighted,z,10,limit=200)[0]
    assert risk>.10
    print(family,'integrated oracle worst-selected old-interval miss',risk)
