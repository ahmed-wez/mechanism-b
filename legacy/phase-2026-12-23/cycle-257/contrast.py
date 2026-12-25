"""Compare a verified live request with a distinct decoy on the same four readings."""
import json
import sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.stats import binom

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-255'))
from witness import Scientist,commission,physical_law,witnesses

def audit_budget(win,loss):
    discord=win+loss
    if win<=loss+1e-12:return None
    bias=win/discord
    if abs(bias-1)<1e-12:bias=1.
    candidates=[]
    for m in range(1,3000):
        k=int(binom.ppf(.95,m,.5))+1
        power=binom.sf(k-1,m,bias)
        if power<=.95:continue
        # N is capped in advance. Act only with m discordant comparisons.
        lo=m-1;hi=m
        while binom.sf(m-1,hi,discord)*power<.95:hi*=2
        while hi-lo>1:
            mid=(hi+lo)//2
            if binom.sf(m-1,mid,discord)*power>=.95:hi=mid
            else:lo=mid
        candidates.append((hi,m,k))
        if m>=min(candidates)[0]:break
    n,m,k=min(candidates)
    return dict(panels=n,discordances=m,wins=k,
                power=float(binom.sf(k-1,m,bias)*binom.sf(m-1,n,discord)),
                false_accept_upper=float(binom.sf(k-1,m,.5)))
def run():
    s=Scientist();commission(s,0,17001);s,_=s.build();commission(s,1,17002)
    s,_=s.build();law=physical_law()
    prior=np.array([s.archive.get(i,0)+1/256 for i in range(256)])
    worlds=np.arange(256)
    @lru_cache(None)
    def mass(mask,answer):return prior[(worlds&mask)==answer].sum()
    @lru_cache(None)
    def plan(mask,answer,r,mode):
        if mask.bit_count()==4:
            v=witnesses(mask,answer);hit=v[r]
            if mode=='blind':return (v.mean(),max(v)),-1
            if mode=='contrast':return (hit-(sum(v)-hit)/5,hit),-1
            return (hit,max(v)),-1
        best=(-2.,-2.);action=-1
        for i in (reversed(range(8)) if mode=='reverse' else range(8)):
            bit=1<<i
            if mask&bit:continue
            m=mask|bit;p=mass(m,answer|bit)/mass(mask,answer)
            l=plan(m,answer,r,mode)[0];h=plan(m,answer|bit,r,mode)[0]
            val=tuple((1-p)*u+p*v for u,v in zip(l,h))
            if val[0]>best[0]+1e-12 or abs(val[0]-best[0])<=1e-12 and val[1]>best[1]+1e-12:
                best,action=val,i
        return best,action
    out={}
    for mode in ['live','reverse','contrast','blind','filtered_blind']:
        stats=np.zeros(5)
        for w in np.flatnonzero(law):
            for r in range(6):
                m=b=0
                for _ in range(4):
                    policy='blind' if mode=='filtered_blind' else mode
                    i=plan(m,b,r,policy)[1];m|=1<<i;b=m&int(w)
                v=witnesses(m,b);genuine=v[r];any_witness=max(v)
                if mode=='filtered_blind':
                    v=v.copy();v[np.arange(6)!=r]=0
                other=np.delete(v,r)
                wins=genuine*(1-other.mean());loss=(1-genuine)*other.mean()
                # Check against separate uniform enumeration of distinct decoys.
                assert np.isclose(wins,np.mean(genuine>other))
                assert np.isclose(loss,np.mean(genuine<other))
                stats+=law[w]/6*np.array([genuine,any_witness,wins,loss,sum(v)])
        hit,any_witness,win,loss,count=stats
        out[mode]=dict(hit=hit,any=any_witness,win=win,loss=loss,visible_types=count,
                       budget=audit_budget(win,loss))
    assert np.isclose(out['blind']['win'],out['blind']['loss'])
    assert np.isclose(out['live']['hit'],.2853581407494451)
    assert np.isclose(out['reverse']['hit'],.3072264264264264)
    for v in out.values():
        d=v['win']+v['loss'];bias=v['win']/d
        v['common_gates']={}
        for n,m,k in [(46,5,5),(279,89,53),(369,126,73)]:
            v['common_gates'][str(n)]=float(binom.sf(m-1,n,d)*binom.sf(k-1,m,bias))
    return out
if __name__=='__main__':print(json.dumps(run(),indent=2))
