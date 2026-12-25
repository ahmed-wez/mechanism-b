import numpy as np
from scipy.optimize import minimize
from design import laws
import json
def value(z):
    act=z[:2];go=z[2:].reshape(2,2,2)
    out=[]
    for s in (0,1):
        l=np.array(laws['swapped'])[:,s]
        u=go[:,:,0]*(1-l)+go[:,:,1]*l
        trans=(1-act)*u[:,0]+act*u[:,1]
        # Discounted occupancy of memory 1 given initial memory 0.
        mass=.8*trans[0]/(1+.8*(trans[0]-trans[1]))
        a=(1-mass)*act[0]+mass*act[1]
        out.append(a if s else 1-a)
    return np.array(out)
def search(weight):
    rng=np.random.default_rng(331)
    target=np.array([1,weight])/(1+weight)
    best=-1
    for start in [rng.random(10) for _ in range(36)]:
        fit=minimize(lambda z:-target@value(z),start,method='L-BFGS-B',bounds=[(0,1)]*10)
        if -fit.fun>best:best=-fit.fun;z=fit.x
    return dict(value=best,rates=value(z).tolist(),z=z.tolist())
print(json.dumps({str(w):search(w) for w in [1,1.4]},indent=2))
