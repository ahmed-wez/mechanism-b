"""Finite construction search for one context-dependent physical control program."""
from collections import Counter,defaultdict
from functools import lru_cache
from itertools import product
from fractions import Fraction as F
import json

LAWS=tuple(product((-1,0,1),repeat=3))
TRAIN=(-2,-1,1,2)
TEST=(-3,3)
PROBES=tuple(product(TRAIN,range(-7,8)))

def aim(g,x):
    a,b,e=g
    return a+b*x+e*max(0,x)

def instrument(g,x,u):
    error=abs(u-aim(g,x))
    return int(error==0)*4,min(error,3)

def observed(g,trial,channel):
    cash,loss=instrument(g,*trial)
    return cash if channel=='cash' else (cash,loss)

@lru_cache(None)
def design(pool,channel):
    best=None
    for trial in PROBES:
        groups=defaultdict(list)
        for g in pool:groups[observed(g,trial,channel)].append(g)
        key=sum(len(v)**2 for v in groups.values())
        if best is None or key<best[0]:best=(key,trial,groups)
    _,trial,groups=best
    assert len(groups)>1
    return trial,{k:tuple(v) for k,v in groups.items()}

def learn(true,channel,pool=LAWS):
    ops=0;log=[]
    while len(pool)>1:
        ops+=len(PROBES)*len(pool)
        trial,groups=design(pool,channel)
        obs=observed(true,trial,channel)
        log.append((trial,obs))
        pool=groups[obs]
    return pool[0],log,ops

def distill(teacher):
    # Fit the three coefficients from actions alone. No physical queries.
    neg2,neg1,pos=(aim(teacher,x) for x in (-2,-1,1))
    b=neg1-neg2;a=neg1+b
    return (a,b,pos-a-b)

def run():
    out={}
    for channel in ('cash','both'):
        counts=Counter();work=0
        for true in LAWS:
            child,log,ops=learn(true,channel)
            assert child==true==distill(child)
            assert all(aim(child,x)==aim(true,x) for x in TEST)
            counts[len(log)]+=1;work+=ops
        out[channel]=dict(assay_histogram=dict(sorted(counts.items())),
             total_assays=sum(k*v for k,v in counts.items()),total_uncached_predictions=work)
    return out
if __name__=='__main__': print(json.dumps(run(),indent=2))
