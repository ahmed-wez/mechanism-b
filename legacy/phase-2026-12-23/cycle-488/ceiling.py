"""Primal and dual checks for average private return at one pooled bit per job."""
import json
import numpy as np
from scipy.optimize import brentq
from batch import HERE,one,freq,h

p=freq/4096
reward=one/(8*freq[:,None])
def trade(price):
    K=np.exp2((reward-1)/price)
    q=np.ones(4)/4
    for _ in range(10000):
        Q=q*K/(K@q)[:,None]
        newer=p@Q
        if max(abs(newer-q))<1e-14:break
        q=newer
    marginal=p@Q
    info=np.sum(p[:,None]*Q*np.log2(Q/marginal))
    value=np.sum(p[:,None]*Q*reward)
    f=1+price*np.dot(p,np.log2(K@q))
    grad=price/np.log(2)*((p/(K@q))@K)
    upper=price+f+max(grad)-q@grad
    return info,value,upper,Q

price=brentq(lambda v:trade(v)[0]-1,.008,.25)
info,value,upper,Q=trade(price)
feasible=min(1.,1/info)
lower=feasible*value+(1-feasible)*.5
error=0
for action in range(4):
    primary,secondary=divmod(action,2)
    error+=np.dot(p*Q[:,action],((primary!=h)*7+(secondary!=h))/8)
print(price,info,lower,upper,error)
assert upper-lower<1e-9 and upper>lower-1e-12
(HERE/'ceiling.json').write_text(json.dumps(dict(price=price,bits=info,primal=lower,dual=upper,
                                                divergence_from_mandate=error,channel=Q.tolist()),indent=2))
