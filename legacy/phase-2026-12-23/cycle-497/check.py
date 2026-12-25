"""Independent enumeration for the resource bounds and conditional one-probe founder gate."""
from itertools import combinations
from collections import defaultdict,Counter
from functools import lru_cache
from pathlib import Path
import json

root=Path(__file__).resolve().parent
ring=range(12)
frames=[[(start+step*i)%12 for i in ring] for start in ring for step in (1,-1)]
pay=[tuple(1 if j%2==0 else (2 if j==1 else -1) for j in f) for f in frames]
def observed(mark):
    out=defaultdict(list)
    for k,frame in enumerate(frames):
        image=sum(1<<i for i,j in enumerate(frame) if j in mark)
        for flip in [0,*[1<<i for i in ring]]:
            out[image^flip].append(k)
    return out

@lru_cache(None)
def best(ids):
    sums=[sum(pay[j][i] for j in ids) for i in ring]
    yes=[i for i,p in enumerate(sums) if p>0]
    return sum(sums[i] for i in yes),sum(frames[j][i]%2 for j in ids for i in yes)
def distance(s,t):
    return min((s-t)%12,(t-s)%12)
front=json.loads((root/'results.json').read_text())['frontier']
for budget in range(5):
    highest=0
    for n in range(budget+1):
        for mark in combinations(ring,n):
            highest=max(highest,sum(best(tuple(v))[0] for v in observed(mark).values()))
    assert highest==front[budget]['p']
out={}
for num in (0,1):
    tot=Counter()
    for ids in observed((0,6)).values():
        options=[]
        for s in ((0,3) if num else (0,)):
            for i in (ring if num else (0,)):
                parts=defaultdict(list)
                for j in ids:
                    parts[distance(frames[j][i],s) if num else 0].append(j)
                gains=[best(tuple(v)) for v in parts.values()]
                options.append((sum(g for g,_ in gains),-sum(a for _,a in gains)))
        g,minus_a=max(options)
        tot.update(founder=g,adverse=-minus_a)
    out[str(num)]=dict(tot)
out['2']=dict(founder=8*24*13,adverse=24*13)
(root/'checks.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
