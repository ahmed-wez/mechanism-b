"""Fit a wiring-response law experimentally; inherit it to plan and score fresh service episodes."""
from functools import lru_cache
import json
import numpy as np

A=np.linspace(-1,1,5)
def law(asym):
    q=.9-.2*(A[:,None]-np.array([-1,1]))**2
    if asym:q[A>0]-=.06
    return q

def models(q,seed):
    rng=np.random.default_rng(seed)
    fit=rng.binomial(48,q);test=rng.binomial(48,q)
    mirror=(fit+fit[::-1,::-1]+1)/98
    unpooled=(fit+1)/50
    blind=np.repeat(((fit.sum(1)+1)/98)[:,None],2,axis=1)
    options=[blind,mirror,unpooled]
    errors=[np.mean((1-p)**2*test/48+p*p*(1-test/48)) for p in options]
    return options,int(np.argmin(errors))

def deploy(fit,true,horizon):
    def reward(j,m):return 1-(A[j]-m)**2/4
    @lru_cache(None)
    def choose(n,k,m):
        p=k/10**12;best=None
        for j in range(6):
            if j==5:
                v=(0.,0.)
                outcomes=[(p,1.),(1-p,0.)]
            else:
                lo,hi=fit[j];prob=(1-p)*lo+p*hi
                v=(prob,reward(j,m))
                outcomes=[(prob,p*hi/prob),(1-prob,p*(1-hi)/(1-prob))]
            pc,hc=v
            if n>1:
                for prob,post in outcomes:
                    if not prob:continue
                    key=round(post*10**12)
                    for mm in (-1,1):
                        _,first,second=choose(n-1,key,mm)
                        pc+=.5*prob*first;hc+=.5*prob*second
            rank=(round(pc,10),round(hc,10))
            if best is None or rank>best[0]:best=(rank,(j,pc,hc))
        return best[1]
    @lru_cache(None)
    def score(n,k,theta):
        p=k/10**12;out=np.zeros(3)
        for m in (-1,1):
            j=choose(n,k,m)[0]
            if j==5:
                v=np.array([0.,0.,1]);tr=[(1.,float(theta))]
            else:
                lo,hi=fit[j];b=(1-p)*lo+p*hi
                chance=true[j,theta];v=np.array([chance,reward(j,m),0.])
                tr=[(chance,p*hi/b),(1-chance,p*(1-hi)/(1-b))]
            if n>1:
                for mass,post in tr:v+=mass*score(n-1,round(post*10**12),theta)
            out+=v/2
        return out
    k=5*10**11
    return (score(horizon,k,0)+score(horizon,k,1))/2

def run():
    out={}
    for asym in (False,True):
        true=law(asym);records=[];choices=[]
        for seed in range(16):
            opts,i=models(true,12400+seed)
            vals=[deploy(p,true,4) for p in opts];records.append([*vals,vals[i]])
            choices.append(i)
        out[str(asym)]=dict(known_law=deploy(true,true,4).tolist(),
                 method_counts=np.bincount(choices,minlength=3).tolist(),
                 mean_values=dict(zip(('blind','mirror','unpooled','chosen'),np.mean(records,axis=0).tolist())))
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2))
