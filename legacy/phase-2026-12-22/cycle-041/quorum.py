"""Locate a high-participation equilibrium of voluntary contingent subscriptions."""
import json
from math import sqrt,log
from pathlib import Path
from scipy.stats import binom
from scipy.optimize import brentq

root=Path(__file__).resolve().parent
def run(n,price=1.25):
    k=n//2
    def advantage(p):
        pivotal=binom.pmf(k-1,n-1,p)
        success=binom.sf(k-1,n,p)
        return (1-p)*pivotal-price*success/(n*p)
    p=brentq(advantage,.5,.75,xtol=1e-14)
    missing=binom.cdf(k-1,n,p)
    assert abs(advantage(p))<1e-10 and 1-p>=price/k
    return dict(pledge_probability=p,missing=missing,uncovered_per_generation=n*missing,
                scaled=missing*sqrt(n*log(n)))
if __name__=='__main__':
    data={n:run(n) for n in (32,128,512,2048,8192)}
    hybrid={}
    for n in (128,512,2048,8192):
        y=min(.625,10*log(n)/n)
        no_sponsor=(1-y/1.25)**(n//2)
        miss=run(n//2,y)['missing']
        hybrid[n]=dict(topup=y,no_sponsor_upper=no_sponsor,quorum_failure=miss,
                       uncovered_per_generation_upper=n*(miss+no_sponsor))
    data={'public_only':data,'split_finance':hybrid}
    (root/'quorum.json').write_text(json.dumps(data,indent=2)+'\n')
    print(data)
