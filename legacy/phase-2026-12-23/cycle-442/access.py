"""Optimize finite live-access experiments; a retained copy inherits the readout and loss event."""
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from scipy.optimize import brentq

HERE=Path(__file__).resolve().parent


def limit(v,lam=1.):
    a=lam/2
    def slope(r):
        return (v-1)*(1+lam+r**(1+a))-(1+a)*r**a*(v+(v-1)*r)
    r=0. if v<=1 else brentq(slope,0,1)
    S=(2+lam)*(1+r)/(2*(1+lam+r**(1+a)))
    E=S*r/(1+r)
    return r,S,E


def compile_policy(k,n,v,always=False):
    h=1/k
    stride=2*k+1
    signal=expit(2*h)
    survive=np.exp(-h*h)
    i=np.arange(n*stride+1)
    p=expit(i*h*h)
    V=v-(1-p)
    rows=[]
    for tick in range(n-1,-1,-1):
        j=i[:tick*stride+1]
        prob=p[:len(j)]
        best=v-(1-prob) if not always else np.full(len(j),-np.inf)
        act=np.zeros(len(j),dtype=int)
        for d in (1,-1):
            plus=prob*(1 if d==1 else survive)
            minus=(1-prob)*(survive if d==1 else 1)
            q=(plus*signal+minus*(1-signal))*V[abs(j+d+2*k)]
            q+=(plus*(1-signal)+minus*signal)*V[abs(j+d-2*k)]
            choose=q>best+1e-13
            best=np.where(choose,q,best);act=np.where(choose,d,act)
        starts=np.r_[0,np.flatnonzero(act[1:]!=act[:-1])+1]
        rows.append([[int(x),int(act[x])] for x in starts])
        V=best
    return dict(k=k,n=n,v=v,score=float(V[0]),rows=rows[::-1])


def replay(pol):
    k,n=pol['k'],pol['n']
    h=1/k; signal=expit(2*h); survive=np.exp(-h*h)
    stride=2*k+1
    total=np.zeros(3)
    for s in (-1,1):
        live=np.array([.5])
        for tick in range(n+1):
            j=np.arange(-stride*tick,stride*tick+1)
            if tick==n:action=np.zeros(len(j),int)
            else:
                starts,vals=np.array(pol['rows'][tick]).T
                action=vals[np.searchsorted(starts,abs(j),side='right')-1]*np.where(j<0,-1,1)
            stop=action==0
            total[0]+=live[stop].sum()
            total[1]+=live[stop&(s*j<0)].sum()+.5*live[stop&(j==0)].sum()
            total[2]+=live[~stop].sum()
            if tick==n:break
            nxt=np.zeros(len(j)+2*stride)
            for d in (-1,1):
                use=live*(action==d)*(1 if d==s else survive)
                for z in (-1,1):
                    start=stride+d+2*k*z
                    nxt[start:start+len(j)]+=use*(signal if z==s else 1-signal)
            live=nxt
    S,E,reads=total
    assert abs(pol['score']-(pol['v']*S-E))<2e-10
    return S,E,reads


def main():
    saved={}
    for name,v,always in [('private',1,False),('protective',1.5,False),('mandatory',1,True)]:
        r,S,E=limit(v)
        print(name,'continuous odds ratio at stop, survival, overall sign error',r,S,E)
        for k in (4,8):
            pol=compile_policy(k,8*k*k,v,always)
            path=HERE/'handoff.json'
            saved[name+str(k)]=pol
            # Serialize/reload the learned decision table before operation.
            sl,err,reads=replay(json.loads(json.dumps(pol)))
            print(k,name,'survival,error,reads,private payoff',sl,err,reads,2+sl-err)
    path.write_text(json.dumps(saved,separators=(',',':')))


if __name__=='__main__':main()
