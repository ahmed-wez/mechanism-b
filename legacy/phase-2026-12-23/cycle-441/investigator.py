"""Plan physical studies in information time and pass executable posterior state."""
import json
from pathlib import Path
import numpy as np
from scipy.special import ndtr,ndtri
from scipy.integrate import quad
ROOT=Path(__file__).resolve().parent


def miss(t,prior):
    if t==0:return min(prior,1-prior)
    h=np.log((1-prior)/prior)/2
    return prior*ndtr((h-t)/np.sqrt(t))+(1-prior)*ndtr((-h-t)/np.sqrt(t))


def schedule(n,total,unit,prior):
    end=round(total/unit)
    J=np.full((n+1,end+1),np.inf)
    next_step=np.zeros((n,end+1),int)
    J[n,end]=0
    for k in range(n-1,-1,-1):
        for pos in range(end):
            sizes=np.arange(1,min(end-pos,int(.5/unit))+1)
            v=unit*sizes
            costs=v*v+v*miss(pos*unit,prior)+J[k+1,pos+sizes]
            j=costs.argmin()
            J[k,pos]=costs[j];next_step[k,pos]=sizes[j]
    assert np.isfinite(J[0,0])
    pos=0; v=[]
    for k in range(n):
        step=next_step[k,pos];v.append(step*unit);pos+=step
    assert pos==end
    return v,J[0,0]


def cost(v,prior,mode):
    clock=0;total=0
    for i,a in enumerate(v):
        if mode=='reset' and i%8==0:clock=0
        err=miss(0 if mode=='frozen' else clock,prior)
        total+=a*a+a*err
        clock+=a
    return total


def live(v, prior, regimes, rng, mode):
    # Only the device and outcome scorer use regimes. The child receives its parent's log odds.
    n=len(regimes); anchor=np.log(prior/(1-prior))
    odds=np.full(n,anchor)
    damage=np.zeros(n,dtype=int)
    for i,a in enumerate(v):
        if i%8==0:
            if mode=='reset':odds=np.full(n,anchor)
            else:
                # Exact binary64 transmission; decoded in a new array.
                odds=np.frombuffer(odds.tobytes(),dtype=np.float64).copy()
        belief=odds if mode!='frozen' else np.full(n,anchor)
        orientation=np.where(belief>0,1,np.where(belief<0,-1,rng.choice([-1,1],n)))
        # Local signed response is recoded using the known orientation.
        output=regimes*orientation*np.sqrt(a)+rng.normal(size=n)
        damage+=rng.random(n)<(a*a+a*(orientation!=regimes))
        odds+=2*np.sqrt(a)*orientation*output
    return np.mean(damage),np.mean((odds>0)!=(regimes==1)),np.std(damage,ddof=1)/np.sqrt(n)


def main():
    v,opt=schedule(64,8,1/64,0.5)
    rule=dict(energy=v,initial_odds=0,update='2*x*orientation*measurement',
              select='sign(log odds); use fair tie coin',handoff_interval=8)
    path=ROOT/'child.json'
    path.write_text(json.dumps(rule,indent=2))
    v=json.loads(path.read_text())['energy']
    constant=[.125]*64
    lo=8**2/64+quad(lambda t:miss(t,.5),0,8)[0]
    print('grid-optimal energy histogram',dict(zip(*[v.tolist() for v in np.unique(v,return_counts=True)])))
    print('lower bound, optimized, equal schedule',lo,opt,cost(constant,.5,'adaptive'))
    for prior in (.5,.9):
        limit=(1-prior)*(1+.5*np.log(prior/(1-prior)))
        approx=quad(lambda t:miss(t,prior),0,np.inf)[0]
        assert np.isclose(approx,limit)
        print('prior, asymptotic floor',prior,limit)
        rng=np.random.default_rng(4410+int(100*prior))
        s=np.where(rng.random(80000)<prior,1,-1)
        for mode in ('adaptive','reset','frozen'):
            exact=cost(v,prior,mode)
            obs,err,se=live(v,prior,s,rng,mode)
            print('mode, exact damage, simulated damage, SE, terminal error',mode,exact,obs,se,err)
            assert abs(exact-obs)<6*se
        print('ideal final error',miss(sum(v),prior))


if __name__=='__main__':main()
