"""Check the sharp density cap by sorting a single competitor's loss gap."""
from game import measure,fit,scenes
import numpy as np,json
r=json.load(open('results.json'));kids=fit(scenes(0,128,-.5,.25))
d,h,g=measure(39801,kids);n=len(h)
order=np.argsort(-g[:,2]);a=g[order,2]-r['margin']
partial=np.cumsum(a);k=int(np.flatnonzero(partial<0)[0])
alpha=-partial[k-1]/a[k]
w=np.zeros(n);w[order[:k]]=1;w[order[k]]=alpha;w/=sum(w)
assert abs(n*max(w)-r['cap'])<1e-8 and min(w@g)>=r['margin']-1e-12
print(json.dumps(dict(full=k,fraction=alpha,verified_cap=n*max(w),
                      reference_displacement={kid.mode:float(w@((kid.act(d)-d[:,2])**2)) for kid in kids} ),indent=2))
