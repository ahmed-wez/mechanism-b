"""Exact causal audit of a learned four-read research policy."""
import json,sys
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.stats import binom

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'cycle-255'))
from witness import Scientist,commission,physical_law,witnesses

def partitions(n):
    if n==0:
        yield []
    else:
        for prior in partitions(n-1):
            yield prior+[1<<(n-1)]
            for i in range(len(prior)):
                out=prior.copy();out[i]|=1<<(n-1);yield out

def run():
    a=Scientist();commission(a,0,17001);a,_=a.build();commission(a,1,17002);a,_=a.build()
    weights=np.array([a.archive.get(i,0)+1/256 for i in range(256)])
    worlds=np.arange(256)
    law=physical_law()
    @lru_cache(None)
    def mass(m,b):
        keep=worlds&m==b
        return float(weights[keep].sum()),float(law[keep].sum())
    @lru_cache(None)
    def head(m,b,r,reverse=False):
        if m.bit_count()==4:
            v=witnesses(m,b);return (v[r],max(v)),-1
        best=(-1.,-1.);site=-1
        for i in (reversed(range(8)) if reverse else range(8)):
            k=1<<i
            if k&m:continue
            p=mass(m|k,b|k)[0]/mass(m,b)[0]
            l=head(m|k,b,r,reverse)[0];h=head(m|k,b|k,r,reverse)[0]
            v=tuple((1-p)*u+p*z for u,z in zip(l,h))
            if v[0]>best[0]+1e-12 or (abs(v[0]-best[0])<=1e-12 and v[1]>best[1]+1e-12):
                best,site=v,i
        return best,site

    @lru_cache(None)
    def allowed(m,b,r,mode):
        if mode=='canonical':return (head(m,b,r)[1],)
        optimum=head(m,b,r)[0]
        sites=[]
        for i in range(8):
            k=1<<i
            if m&k:continue
            p=mass(m|k,b|k)[0]/mass(m,b)[0]
            vals=[(1-p)*u+p*v for u,v in zip(head(m|k,b,r)[0],head(m|k,b|k,r)[0])]
            size=2 if mode=='lex' else 1
            if all(abs(vals[j]-optimum[j])<=1e-12 for j in range(size)):sites.append(i)
        return tuple(sites)
    @lru_cache(None)
    def retain(m,b,rs,length,mode):
        # Joint mass of passing worlds times the number of supported requests.
        if m.bit_count()==length or not rs:return mass(m,b)[1]*rs.bit_count()
        branches={}
        for r in range(6):
            if rs&(1<<r):
                for i in allowed(m,b,r,mode):
                    branches[i]=branches.get(i,0)|(1<<r)
        return max(retain(m|(1<<i),b,subset,length,mode)+retain(m|(1<<i),b|(1<<i),subset,length,mode)
                   for i,subset in branches.items())
    windows={}
    parts=list(partitions(6))
    assert len(parts)==203
    for length in range(1,5):
        best={}
        for part in parts:
            rate=sum(retain(0,0,rs,length,"canonical") for rs in part)/6
            n=len(part)
            if n not in best or rate>best[n]['pass']+1e-12:
                best[n]={'pass':rate,'groups':part}
        windows[length]=best
    # Direct independent enumeration of the six live vs six simulated requests.
    matched=hits=placebo=private=reverse_pass=reverse_hits=0.
    for w in np.flatnonzero(law):
        history=[]
        for r in range(6):
            m=b=0;path=[]
            for _ in range(4):
                i=head(m,b,r)[1];path.append(i);m|=1<<i;b=int(w)&m
            v=witnesses(m,b);history.append(path)
            alt=[];am=ab=0
            for _ in range(4):
                i=head(am,ab,r,True)[1];assert i in allowed(am,ab,r,'lex')
                alt.append(i);am|=1<<i;ab=int(w)&am
            reverse_pass+=law[w]*(alt==path)/6;reverse_hits+=law[w]*witnesses(am,ab)[r]/6
            hits+=law[w]*v[r]/6;placebo+=law[w]*v.mean()/6;private+=law[w]*max(v)/6
        matched+=law[w]*sum(p==q for p in history for q in history)/36
    assert abs(hits-.2853581407494451)<1e-12 and matched<=windows[4][1]['pass']+1e-12
    # Exact monotone binomial decision for the two specified Bernoulli models.
    for n in range(1,2001):
        threshold=int(binom.ppf(.95,n,placebo))+1
        power=float(binom.sf(threshold-1,n,hits))
        if power>=.95:break
    else:raise AssertionError('no test')
    # Exact outcome-only upper bound for ANY request-blind four-read planner.
    @lru_cache(None)
    def blind_value(m,b):
        if m.bit_count()==4:return mass(m,b)[1]*witnesses(m,b).mean()
        return max(blind_value(m|(1<<i),b)+blind_value(m|(1<<i),b|(1<<i))
                   for i in range(8) if not m&(1<<i))
    upper=blind_value(0,0)
    sizes=np.arange(1,50001)
    cuts=binom.ppf(.95,sizes,upper).astype(int)+1
    detect=binom.sf(cuts-1,sizes,hits)
    ix=np.flatnonzero(detect>=.95)[0]
    robust=dict(null_upper=upper,n=int(sizes[ix]),k=int(cuts[ix]),power=float(detect[ix]),
                false_pass=float(binom.sf(cuts[ix]-1,sizes[ix],upper)))
    return dict(robust_outcome_test=robust,windows=windows,alternative_validity={mode:retain(0,0,63,4,mode)/6 for mode in ['canonical','lex','primary']},
                reversed_ties=dict(canonical_pass=reverse_pass,actual_request=reverse_hits),trace_pass_uniform_fake=matched,success_live=hits,success_fake=placebo,
                private=private,outcome_test=dict(n=n,k=threshold,power=power,
                false_pass=float(binom.sf(threshold-1,n,placebo))))
if __name__=='__main__':print(json.dumps(run(),indent=2))
