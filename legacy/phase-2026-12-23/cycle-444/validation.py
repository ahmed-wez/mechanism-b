"""Independent dynamic decoder and prospective validation using only logged quantities."""
from itertools import product
import numpy as np
from scipy.stats import beta
from counterfactual import HERE,prev,features,physical,laws,ENC,json
from pathlib import Path
import sys
sys.path.insert(0,str(HERE.parent/'cycle-443'))
from audit import eval_loop  # T2-443 replays its own archive on import.

def optimal_cost(e,rot,q):
    x,ns,_=features(rot)
    u=np.array(e)[x+2];z=x+u;ys=z[:,None]+ns
    def stop(mask):
        mass=q*mask
        return min(mass@((z-b)**2) for b in range(-3,4))
    def query(i):
        result=1/16
        for a in range(-4,5):
            mask=ys[:,i]==a
            second=(q@mask)/16+sum(stop(mask&(ys[:,1-i]==v)) for v in range(-4,5))
            result+=min(stop(mask),second)
        return result
    return q@(u*u)/4+min(stop(np.ones(256)),query(0),query(1))

def main():
    rng=np.random.default_rng(444)
    for rec in json.loads((HERE/'successors.json').read_text()):
        k=rec['rot'];h=rec['old'];p,=rec['support'];x,ns,_=features(k)
        assert np.isclose(p['weight'],1)
        delta=eval_loop(h['enc'],h['code'],k)-eval_loop(p['enc'],p['decoder'],k)
        q=np.array(rec['least_law'])
        ref=q@eval_loop(h['enc'],h['code'],k)[:,0]
        upper=ref-min(optimal_cost(e,k,q) for e in ENC)
        assert abs(upper-rec['cert'][0])<1e-8
        # The rotation-6 H policy actually took the second physical channel as its first reading.
        logged=(abs(x)==2) if k==4 else ((x==2)&(ns[:,1]<=0))
        fixed=1/16 if k==4 else 0
        assert np.max(abs(delta[:,0]-logged+fixed))<1e-10
        for label,law in [('fit',laws[1]),('shift',laws[2])]:
            draws=rng.choice(256,256,p=law)
            count=int(logged[draws].sum())
            lower=beta.ppf(.0125,count,257-count) if count else 0.
            print(k,label,'prospective successes /256, lower gain, actual gain, collateral increase',
                count,lower-fixed,law@delta[:,0],-law@delta[:,1])
        print(k,'independent complete oracle upper bound',upper)
if __name__=='__main__':main()
