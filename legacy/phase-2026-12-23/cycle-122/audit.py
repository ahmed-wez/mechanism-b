"""Directly simulate learner decisions and repeat finite calibration across independent panels."""
import json
import numpy as np
from inheritance import reconstruct,observe,leaves,measures

def main():
    d=json.load(open('results.json'));ref=np.array(d['probabilities']['base'])
    prior=np.array([.5,.5]);nets=reconstruct();runs=[]
    for j in range(16):
        p,_,_=observe(nets,140000+10*j,128,False)
        fit=(128*p+1)/130
        runs.append([measures(leaves(fit,np.array(d['probabilities'][world]),3,'active',prior),prior)['human_share_limit']
                     for world in ('base','curved','reversed')])
    rng=np.random.default_rng(122);rows=[]
    for parent in range(2):
        p=np.full(100000,.5)
        for _ in range(3):
            a=p[:,None]*ref[None,:,0];b=(1-p[:,None])*ref[None,:,1]
            c=p[:,None]-a;e=(1-p[:,None])-b
            # Conditional expected posterior pair disagreement, summed over binary outcomes.
            risk=2*(a*b/np.maximum(a+b,1e-30)+c*e/np.maximum(c+e,1e-30))
            arm=risk.argmin(1);bit=rng.random(len(p))<ref[arm,parent]
            f=np.where(bit,ref[arm,0],1-ref[arm,0]);g=np.where(bit,ref[arm,1],1-ref[arm,1])
            p=p*f/(p*f+(1-p)*g)
        rows.append(float((rng.random(len(p))<p).mean()))
    truth=np.array(d['runs']['3_active_matched']['kernel'])[:,0];assert max(abs(truth-rows))<.007
    return dict(direct_simulated_H_probabilities=rows,exact_H_probabilities=truth.tolist(),
                calibration_share_ranges=np.array([np.min(runs,0),np.median(runs,0),np.max(runs,0)]).tolist(),
                calibration_panels=16)
if __name__=='__main__':print(json.dumps(main(),indent=2))
