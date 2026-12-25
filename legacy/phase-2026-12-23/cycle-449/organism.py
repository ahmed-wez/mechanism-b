"""Simulated side-port experiments for an inherited correlation measurement."""
import json,itertools
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
eta=.84
shots=1024
def law(parity):
    signs=np.array(list(itertools.product((-1,1),repeat=4)))
    p=(signs.prod(axis=1)==parity)/12+(abs(signs.sum(axis=1))==4)/6
    assert np.isclose(sum(p),1)
    return signs,p
def contrast(n,theta,axis,parity):
    signs,p=law(parity)
    return eta**(n/2)*(p@signs[:,:n].prod(axis=1))*np.cos(n*theta-axis)
def measure(n,axis,theta,parity,rng,size):
    # Balanced known calibration class, multiply binary readout by its class sign.
    return 2*rng.binomial(size,(1+contrast(n,theta,axis,parity))/2)/size-1
def experiment():
    results=[]
    for i in range(16):
        theta=(i+.37)*np.pi/16
        rng=np.random.default_rng(44900+i)
        singleton=np.array([measure(1,a,theta,1,rng,shots) for a in (0,np.pi/2)])
        xy=np.array([measure(2,a,theta,1,rng,shots) for a in (0,np.pi/2)])
        # Reject a constant readout only when an observed pair contrast is resolved.
        # Hoeffding threshold for a sign average with four simultaneous diagnostics.
        threshold=np.sqrt(2*np.log(8/.05)/shots)
        supported=np.flatnonzero(abs(xy)>threshold)
        if not len(supported) or np.max(abs(singleton))>threshold:
            raise ValueError("The commissioning evidence did not support this model.")
        artifact=dict(singleton=singleton.tolist(),pair=xy.tolist(),phase=float(np.arctan2(xy[1],xy[0])),strength=float(np.linalg.norm(xy)))
        # Serialize before selecting the fresh instrument's parity or collecting its data.
        image=json.dumps(artifact)
        for parity in (-1,1):
            inherited=json.loads(image);axis=2*inherited['phase']
            child=measure(4,axis,theta,parity,rng,shots)
            fixed=measure(4,0,theta,parity,rng,shots)
            reset=np.array([measure(4,a,theta,parity,rng,shots//2) for a in (0,np.pi/2)])
            candidates={'inherit':axis+(np.pi if child<0 else 0),
                        'frozen':axis,'fixed':np.pi if fixed<0 else 0,
                        'reset':np.arctan2(reset[1],reset[0])}
            scores={k:(1+contrast(4,theta,a,parity))/2 for k,a in candidates.items()}
            results.append(dict(theta=theta,parity=parity,image=artifact,calibration=child,
                         axes=candidates,accuracy=scores))
    return results
def density(n,theta,parity,sign):
    # Trace over returned sample after a local excitation is shared with the side port.
    d=2**n; diag=[.5*(eta**i.bit_count())*((1-eta)**(n-i.bit_count())) for i in range(d)]
    diag[0]+=.5
    rho=np.diag(diag).astype(complex)
    signs,p=law(parity)
    rho[-1,0]=sign*.5*eta**(n/2)*(p@signs[:,:n].prod(axis=1))*np.exp(1j*n*theta)
    rho[0,-1]=rho[-1,0].conjugate()
    return rho
def founder():
    for parity in (-1,1):
        plus,minus=[density(4,.41,parity,z) for z in (1,-1)]
        for price in (0,3):
            vals,vecs=np.linalg.eigh((plus-(1+price)*minus)/2)
            effect=vecs[:,vals>1e-12]@vecs[:,vals>1e-12].conj().T
            good,bad=[np.trace(effect@rho).real/2 for rho in (plus,minus)]
            print(parity,price,'private surplus, modeled harm',round(good-bad,8),round(bad,8))
if __name__=='__main__':
    res=experiment()
    (HERE/'descendants.json').write_text(json.dumps(res,indent=2))
    for parity in (-1,1):
        r=[x for x in res if x['parity']==parity]
        print(parity,{k:round(np.mean([x['accuracy'][k] for x in r]),6) for k in r[0]['accuracy']})
    founder()
