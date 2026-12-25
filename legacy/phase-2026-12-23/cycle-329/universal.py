"""Integer-code constructor and independently executed receiver, with no future schedule at encoding."""
from inherit import replay,old,split_band,root
import json,os
import numpy as np

def state(star):
    d=star[2][:32].copy()
    ticks=np.rint(1000*d[:,1]).astype(int)
    assert np.max(abs(ticks-1000*d[:,1]))<1e-6
    center=int(np.median(2*ticks))
    residual=2*ticks-center
    d[:,1]=residual/2000
    model=replay.Scientist(d)
    model.predict(d[0,0])
    phase=((d[:,0]-d[0,0])*model.freq)%1
    assert len(np.unique(phase))==len(phase)
    return dict(phase=phase,time=d[0,0],freq=model.freq,residual=residual),center

def cuts(s):
    v=s['residual'][np.argsort(s['phase'])]
    loop=np.concatenate((v,v[:4]))
    return np.convolve(loop,np.ones(5,int),mode='valid')

def local(s,t):
    phase=((t-s['time'])*s['freq'])%1
    distance=abs((s['phase']-phase+.5)%1-.5)
    return sum(s['residual'][np.argsort(distance)[:5]])

def run(pairs):
    bits=[];one=[];full=[];third=[];cases=0
    for a,b,events in pairs:
        u,c0=state(a);v,c1=state(b)
        differences=np.unique(cuts(v)[:,None]-cuts(u))
        rank=int(np.searchsorted(differences,5*(c0-c1),side='left'))
        payload=json.dumps(rank)
        # Receiver regenerates dictionary from centered state and reads only rank.
        dictionary=np.unique(cuts(v)[:,None]-cuts(u))
        rank=json.loads(payload)
        bits.append(int(np.ceil(np.log2(len(dictionary)+1))))
        z=[];w=[];e=[]
        for (ta,ma),(tb,mb) in events:
            threshold=local(v,tb)-local(u,ta)
            idx=np.searchsorted(dictionary,threshold)
            assert dictionary[idx]==threshold
            decision=int(idx<rank)
            native=int(5*(c0-c1)>threshold)
            assert decision==native
            def win(action):
                return .5+.5*(2*action-1)*np.sign(ma-mb)
            z.append(win(decision));w.append(win(int(c0>c1)))
            # Audit a future unscheduled phase pair, no outcome needed.
            t2=local(v,tb+1.25)-local(u,ta+2.75)
            j=np.searchsorted(dictionary,t2)
            assert dictionary[j]==t2 and (j<rank)==(5*(c0-c1)>t2)
            cases+=1
        one.append(np.mean(w));full.append(np.mean(z))
    return dict(total_bits=sum(bits),max_bits=max(bits),min_bits=min(bits),schedule_tests=cases,
                one_bit_private=np.mean(one),restored_private=np.mean(full))
os.chdir(old)
pairs,_=replay.build()
print(json.dumps({band:run(split_band(pairs[len(pairs)//2:],i)) for band,i in [('g',1),('u',0)]},indent=2))
