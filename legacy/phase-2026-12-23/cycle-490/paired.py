"""Exact four-message coloring audit for a pair of jobs; no private per-case scratch channel."""
from itertools import product
import json
from fractions import Fraction as F
from pathlib import Path
here=Path(__file__).resolve().parent
def solve(fault):
    local=list(product(range(2),repeat=2))
    def outputs(h,v):
        return [v,2 if h==0 else 0 if fault and v==1 else v]
    support=[outputs(*x) for x in local]
    states=list(product(range(4),repeat=2))
    common=[(local[i][0],local[j][0]) for i,j in states]
    secondary=[(local[i][1],local[j][1]) for i,j in states]
    adj=[set() for x in states]
    for i,(x,y) in enumerate(states):
        for j,(u,v) in enumerate(states):
            if common[i]!=common[j] and set(support[x])&set(support[u]) and set(support[y])&set(support[v]):
                adj[i].add(j)
    # Fix four forced distinct color names on the canonical mixed output (0,0).
    color=[-1]*16
    for i,(x,y) in enumerate(states):
        if secondary[i]==(0,0):
            color[i]=2*common[i][0]+common[i][1]
    total=0;best=0;bestcode=None
    def search():
        nonlocal total,best,bestcode
        if -1 not in color:
            total+=1
            bins={}
            for j,(x,y) in enumerate(states):
                w=(73 if local[x][0]==local[x][1] else 55)*(73 if local[y][0]==local[y][1] else 55)
                for z in product(support[x],support[y]):
                    key=(color[j],z)
                    scores=bins.setdefault(key,[0]*4)
                    a,b=secondary[j];scores[a]+=w;scores[2+b]+=w
            value=sum(max(v[:2])+max(v[2:]) for v in bins.values())
            if value>best:best=value;bestcode=color.copy()
            return
        candidates=[(set(range(4))-{color[k] for k in adj[i]},i) for i,v in enumerate(color) if v<0]
        choices,i=min(candidates,key=lambda pair:len(pair[0]))
        for v in choices:
            color[i]=v;search();color[i]=-1
    search()
    return dict(colorings=total,best_secondary=str(F(best,2*4*256**2)),code=bestcode)
if __name__=='__main__':
    r=[solve(f) for f in [False,True]]
    print(r)
    (here/'paired.json').write_text(json.dumps(r,indent=2))
