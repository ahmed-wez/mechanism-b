"""Optimal scalar Gaussian readout and a finite matrix-balanced planar instrument."""
from pathlib import Path
import json,numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm
HERE=Path(__file__).resolve().parent
def scalar():
    def cost(r):
        s=brentq(lambda s:s*np.exp(-s*s/2)-r*np.exp(-r*r/2),1.,16.)
        return 2*norm.pdf(r)*(1-r*r)*(s-r)/(s+r)
    return 1-quad(cost,0.,1.,epsabs=1e-12)[0]
def encode(X,rotation,bins):
    # The rotation is public and fixed for the lifetime of each plant.
    ang=(np.arctan2(X[:,1],X[:,0])-rotation)%(2*np.pi)
    quadnum=np.floor(ang/(np.pi/2)).astype(int)
    small=np.minimum(bins-1,np.floor((ang%(np.pi/2))/(np.pi/(2*bins))).astype(int))
    theta=rotation+(small+.5)*np.pi/(2*bins)+(quadnum//2)*np.pi+np.pi/4
    length=np.sqrt(np.pi)/2*np.sinc(1/(4*bins))
    return length*np.stack([np.cos(theta),np.sin(theta)],axis=1),2*small+quadnum//2
def verify(seed=143):
    rng=np.random.default_rng(seed)
    X=rng.normal(size=(400000,2))
    rot=rng.integers(0,2,len(X))*np.pi/2
    pred,code=encode(X,rot,8)
    keys=code+16*(rot>0)
    worst=0.
    for k in np.unique(keys):
        cell=X[keys==k]
        worst=max(worst,float(np.max(abs(cell.T@cell/len(cell)-np.eye(2)))))
    cov=pred.T@pred/len(pred)
    gain=np.mean(np.sum(X**2-(X-pred)**2,axis=1))
    return dict(scalar_optimum=scalar(),expected_plane_trace=np.pi/4*np.sinc(1/32)**2,
                observed_trace=gain,pred_eigenvalues=np.linalg.eigvalsh(cov).tolist(),max_cell_second_error=worst)
if __name__=='__main__':
    out=verify();(HERE/'pairing.json').write_text(json.dumps(out,indent=2)+'\n');print(out)
