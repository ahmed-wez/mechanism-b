"""Requalify consent on triple jobs using a predecessor's pair-job evidence."""
import json
from fractions import Fraction as F
from functools import lru_cache
from pathlib import Path
from standing import masks
data=json.loads(Path(__file__).with_name('results.json').read_text())
teacher=next(r for r in data['runs'] if r['width']==3 and r['budget']==4)
pairs=masks(5,2); jobs=masks(5,3)
probes=[q for n in (1,2,3) for q in masks(5,n)]
def hit(i,q):
    return i!=0 and q & pairs[i-1]==pairs[i-1]
def reply(w,q):
    return (1 if w>0 else -1) if hit(abs(w),q) else 0
weights={0:10,**{w:1 for i in range(1,11) for w in (i,-i)}}
def safe_jobs(support):
    return [q for q in jobs if all(w>=0 or not hit(-w,q) for w in support)]
@lru_cache(None)
def choose(support):
    service=len(safe_jobs(support))
    best=(F(service),F(service),0)
    for q in probes:
        total=sum(weights[w] for w in support)
        after=F(0)
        for obs in (-1,0,1):
            part=[w for w in support if reply(w,q)==obs]
            if part: after+=F(sum(weights[w] for w in part),total)*len(safe_jobs(part))
        if after-1>best[0]: best=(after-1,after,q)
    return best
def compare(mode):
    service=errors=cost=F(0)
    for row in teacher['trace']:
        old=row['world']
        geometry=list(range(11)) if mode=='reset' else [i for i in range(11)
            if all(hit(i,q)==bool(obs) for q,obs in row['probes'])]
        support=tuple(w for w in weights if abs(w) in geometry)
        for w in ({old,-old} if old else {0}):
            p=F(weights[old],30)*(F(1,2) if old else 1)
            if mode=='stale':
                possible=[v for v in weights if all(reply(v,q)==obs for q,obs in row['probes'])]
                dispatched=safe_jobs(possible); q=0
            else:
                q=choose(support)[2]
                possible=[v for v in support if not q or reply(v,q)==reply(w,q)]
                dispatched=safe_jobs(possible)
            bad=sum(w<0 and hit(abs(w),j) for j in dispatched)
            errors+=p*bad; service+=p*(len(dispatched)-bad); cost+=p*bool(q)
    return {k:str(v) for k,v in dict(useful=service,unauthorized=errors,cost=cost,net=service-cost).items()}
result={mode:compare(mode) for mode in ['reset','stale','requalify']}
assert result['requalify']['unauthorized']=='0' and result['reset']['unauthorized']=='0'
print(json.dumps(result,indent=2))
