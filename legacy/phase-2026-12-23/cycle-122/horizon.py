"""Verify changing-fidelity limit against the complete binomial sufficient statistic."""
import json
from math import sqrt
import numpy as np
from scipy.stats import binom

def mixing(n,a,b,prior):
    x=np.arange(n+1)
    f,g=binom.pmf(x,n,a),binom.pmf(x,n,b)
    total=prior*f+(1-prior)*g
    rho=(f*(g/np.where(total>0,total,1))).sum()
    assert -1e-12<=rho<=1+1e-12
    return rho

def main():
    data=json.load(open('results.json')); probs=data['probabilities']['base']
    affinities=[sqrt(a*b)+sqrt((1-a)*(1-b)) for a,b in probs]
    site=int(np.argmin(affinities));a,b=probs[site];h=affinities[site]
    output={}
    for prior in (.2,.5,.8):
        leftover=1.;path={}
        for t in range(1,101):
            rho=mixing(t,a,b,prior)
            assert rho<=h**t/(2*sqrt(prior*(1-prior)))+1e-12
            leftover*=1-rho
            if t in (1,5,20,100):path[t]=prior*(1-leftover)
        remainder=h**101/((1-h)*2*sqrt(prior*(1-prior)))
        output[str(prior)]={'human_from_all_private':path,'tail_increment_bound':prior*leftover*remainder,
          'fixed_one_read_at_generation_100':prior*(1-(1-mixing(1,a,b,prior))**100)}
    return dict(site=site,likelihoods=[a,b],affinity=h,schedule=output)
if __name__=='__main__':print(json.dumps(main(),indent=2))
