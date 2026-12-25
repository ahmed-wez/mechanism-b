"""Learn which pair of instrument contacts measures the original physical precursor."""
from functools import lru_cache
from fractions import Fraction as F
from itertools import product, combinations
from collections import defaultdict
import json

H=tuple((a,b,pol) for a,b in combinations(range(3),2) for pol in range(2))
bits=tuple(product(range(2),repeat=3))
delta=F(7,16)
base=F(17,8)
subsets=tuple(combinations(range(3),2))+((0,1,2),)
def read(h,b):return b[h[0]]^b[h[1]]^h[2]
def fee(pins):return F(1,64) if len(pins)==2 else F(1,32)

@lru_cache(None)
def calibrate(prior,standard,pins):
    by=defaultdict(lambda:[F(0)]*6)
    for i,h in enumerate(H):
        for b in bits:
            if read(h,b)==standard:
                by[tuple(b[j] for j in pins)][i]+=prior[i]/4
    return [(sum(p),tuple(x/sum(p) for x in p)) for p in by.values() if sum(p)]
@lru_cache(None)
def field(prior,pins):
    # Actual S is fair. A raw contact vector is uniform under every instrument hypothesis.
    # Certified only if every consistent physical explanation gives the same S.
    n=len(pins);by=defaultdict(set)
    for i,h in enumerate(H):
        if prior[i]:
            for b in bits:by[tuple(b[j] for j in pins)].add(read(h,b))
    cert=F(sum(len(labels)==1 for labels in by.values()),2**n)
    # A pattern and its complement need not swap the label for a fixed pair.
    gross=served=buyers=F(0)
    for i,h in enumerate(H):
        for b in bits:
            w=prior[i]/8;s=read(h,b);q=(delta,1-delta)[s]
            if len(by[tuple(b[j] for j in pins)])==1:
                gross+=w*(F(3,4)+3*q);served+=w*(q+(1-q)/2)
            else:
                gross+=w*q*F(15,4);served+=w*q
    return gross-fee(pins),served,cert
def run(sites,budget):
    prior=tuple(F(1,6) for h in H)
    @lru_cache(None)
    def dp(p,n,k):
        # Components: expected founder profit, filled slots, certified cases, calibration trials,
        # credits spent on measurements, and first decision. New sites have distinct specimens.
        if n==0:return (F(0),)*5+('stop',)
        next_site=dp(p,n-1,k)
        def act(tag,now,child):
            return tuple(x+y for x,y in zip(now,child[:5]))+(tag,)
        options=[act('pooled coverage',(base,F(3,4),0,0,0),next_site)]
        for pins in subsets:
            c,served,cert=field(p,pins)
            options.append(act('read original '+str(pins),(c,served,cert,0,fee(pins)),next_site))
            if k:
                for s in range(2):
                    kids=[(w,dp(post,n,k-1)) for w,post in calibrate(p,s,pins)]
                    ev=tuple(sum(w*r[j] for w,r in kids) for j in range(5))
                    options.append(act('calibrate '+str((s,pins)),(-fee(pins),0,0,1,fee(pins)),ev))
        return max(options,key=lambda r:(r[0],r[1],-r[4]))
    ans=dp(prior,sites,budget)
    return dict(sites=sites,max_calibration_trials=budget,profit=ans[0],filled=ans[1],
                certified=ans[2],trials=ans[3],measurement_cost=ans[4],first=ans[5])
if __name__=='__main__':
    print(json.dumps([run(n,k) for n,k in ((1,0),(1,3),(2,3),(4,3))],default=str,indent=2))
