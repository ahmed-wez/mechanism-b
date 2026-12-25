"""Direct optimization, independent symmetric least squares, and calibrated update replay."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

base=Path(__file__).resolve().parent.parent/'cycle-328'
dev=np.load(base/'g_dev.npz')['features'][:,1,2:]
hold=np.load(base/'i_test.npz')['ids'][::2,0]
checkpoints=json.loads(Path('checkpoints.json').read_text())
report=json.loads(Path('stationary.json').read_text())
for name,c in checkpoints.items():
    U=np.asarray(c['U']);Y=U@np.diag([1,3])
    basis=[]
    for i in range(3):
        for j in range(i+1):
            B=np.zeros((3,3));B[i,j]=B[j,i]=1;basis.append(B)
    X=np.column_stack([(b@U).ravel() for b in basis])
    res=Y.ravel()-X@np.linalg.lstsq(X,Y.ravel(),rcond=None)[0]
    assert np.isclose(res@res,np.sum((np.array(c['M'])@U-Y)**2))
    a=np.load(base/(name+'.npz'));g=a['groups'];mask=np.isin(a['ids'][g,0],hold)
    x=(a['features'][mask,1,2:]-dev.mean(0))/dev.std(0);x=np.c_[np.ones(len(x)),x]
    y=a['labels'][mask];g=g[mask];cnt=np.bincount(g)
    w=1/(cnt[g]*len(np.unique(g)))
    t0=np.asarray(c['theta']);root=np.sqrt(w)[:,None]
    p=np.linalg.lstsq(root*x,root[:,0]*(y@np.array([.25,.75])),rcond=None)[0]
    def loss(t):return (w@(x@(t-p))**2)/2
    def constraint(t):return -(x@(t-t0))@(w*(x@t-y.mean(1)))
    solved=minimize(loss,t0,method='SLSQP',constraints=[dict(type='ineq',fun=constraint)],
                    options={'ftol':1e-13,'maxiter':200})
    assert solved.success and np.isclose(solved.fun,report[name]['convex_gap'],atol=1e-8)
    # Match private weighting *for arbitrary data* with a shared two-draw sampler:
    # expected gradient weights are 1/4,3/4. Explicit weighting matches exactly.
    L=np.array(c['pooled_body']['L'])
    assert np.allclose(L@L.T@(U.sum(1)/2),U@np.array([.25,.75]))
print('Both channels, both wavelengths: symmetric LS residuals, direct constrained optima, and pooled updates verified.')
