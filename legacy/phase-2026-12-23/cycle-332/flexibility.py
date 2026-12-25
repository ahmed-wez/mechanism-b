from landscape import *
from options import equivalent
import json
from itertools import combinations
ready=np.array([i for i,c in enumerate(codes) if equivalent(c)])
maxima={}
for r in (1,1.4,2):
    score=np.round((rates[:,0]+r*rates[:,1])/(1+r),12)
    goal=np.flatnonzero(score==score.max())
    dist=np.array([min(sum(x!=y for x,y in zip(codes[s],codes[j])) for j in goal) for s in ready])
    maxima[r]=dist
out={}
for budget in range(1,5):
    out[budget]=dict(individual=[int(np.sum(v<=budget)) for v in maxima.values()],
                     common=int(np.sum(np.max(list(maxima.values()),axis=0)<=budget)))
print(json.dumps(out,indent=2))
