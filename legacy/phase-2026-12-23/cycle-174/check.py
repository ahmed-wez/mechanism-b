"""Enumerate every deterministic experimental tree on two audit splits without hull pruning."""
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import json
from frontier import Scientist,commission

def check(r,wts):
    probes=tuple(r['probe_sites'])
    targets=set(range(8))-set(probes)
    @lru_cache(None)
    def trees(left,worlds):
        mass=sum(wts[w] for w in worlds)
        if len(left)==1:
            correct=sum(max(sum(wts[w] for w in worlds if w>>q&1==b)
                            for b in [0,1]) for q in targets)
            return Counter({(0,correct):1})
        out=Counter()
        for q in left:
            rem=tuple(i for i in left if i!=q)
            for (z,s),n in trees(rem,worlds).items():out[z+mass,s]+=n
            v0=tuple(w for w in worlds if not (w>>q)&1)
            v1=tuple(w for w in worlds if (w>>q)&1)
            for ((a,b),i),((c,d),j) in product(trees(rem,v0).items(),trees(rem,v1).items()):
                out[a+c,b+d]+=i*j
        return out
    counts=trees(probes,tuple(range(256)))
    hull=r['frontier']
    assert all(tuple(p) in counts for p in hull)
    for (a,b),(c,d) in zip(hull,hull[1:]):
        assert all((s-b)*(c-a)<=(d-b)*(z-a) for z,s in counts)
    assert min(p[0] for p in counts)==hull[0][0] and max(p[0] for p in counts)==hull[-1][0]
    return {'probes':probes,'trees':sum(counts.values()),'distinct_pairs':len(counts)}
r=json.loads(Path('results.json').read_text())
s=Scientist();commission(s,0,17001);g,_=s.build();commission(g,1,17002)
weights=[1+256*g.archive.get(i,0) for i in range(256)]
tests=[check(next(rec for rec in r['records'] if (rec['free_zeros']==0)==zero),weights) for zero in (False,True)]
print(tests)
data=r['records']
def held_owner(x):
    z,s,h=x['held']
    return s+z/4
gaps=[held_owner(x['owner'])-held_owner(x['human']) for x in data]
eps=1e-10
positive=[x for x in data if x['free_zeros']==0]
def threshold(x):
    hull=x['frontier'];z,s=hull[0];y,t=hull[1]
    return (s-t)/(y-z)
thresholds=[threshold(x) for x in positive]
summary=dict(independent=tests,held_win=sum(d>eps for d in gaps),held_loss=sum(d< -eps for d in gaps),
             held_tie=sum(abs(d)<=eps for d in gaps),min_gap=min(gaps),max_gap=max(gaps),
             threshold_range=[min(thresholds),max(thresholds)],
             strict_zero_at_quarter=sum(c>.25 for c in thresholds),mean_gap=sum(gaps)/len(gaps))
Path('checks.json').write_text(json.dumps(summary,indent=2))
print(summary)
