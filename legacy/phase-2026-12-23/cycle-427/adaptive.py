"""Exact matched four-cartridge research budget, optional restarts on fresh specimens."""
from study import marks,harm,done,L,seq,targets,pairs,K
import numpy as np
from functools import lru_cache
import json
from pathlib import Path
here=Path(__file__).resolve().parent
def solve(info,k,requests):
    signals=marks if info=='dense' else (marks!=0).astype(int)
    scale=len(requests)
    @lru_cache(None)
    def plan(ids,b):
        keep=list(ids)
        money=damage=0
        for t in requests:
            p=6*((done[:,keep]&t)==t).sum(axis=1)-len(ids)*L
            h=harm[:,keep].sum(axis=1)
            a=max(range(len(seq)),key=lambda a:(p[a]-k*h[a],p[a],-h[a],-a))
            money+=8*p[a];damage+=8*h[a]
        best=(money,damage,0,())
        for a in range(1,len(seq)):
            if L[a]>b:continue
            gs={}
            for i in ids:gs.setdefault(int(signals[a,i]),[]).append(i)
            if len(gs)==1:continue
            children=[plan(tuple(g),b-int(L[a])) for g in gs.values()]
            m=sum(c[0] for c in children)-scale*len(ids)*L[a]
            h=sum(c[1] for c in children)+scale*sum(harm[a,i] for i in ids)
            cost=sum(c[2] for c in children)+scale*len(ids)*L[a]
            if (m-k*h,m,-h,-cost)>(best[0]-k*best[1],best[0],-best[1],-best[2]):
                best=(m,h,cost,seq[a])
        return best
    def export(ids,b):
        _,_,_,s=plan(ids,b)
        keep=list(ids)
        if not s:
            rows=[]
            for t in requests:
                p=6*((done[:,keep]&t)==t).sum(axis=1)-len(ids)*L
                h=harm[:,keep].sum(axis=1)
                a=max(range(len(seq)),key=lambda a:(p[a]-k*h[a],p[a],-h[a],-a))
                rows.append(seq[a])
            return {'jobs':rows}
        a=seq.index(s)
        gs={}
        for i in ids:gs.setdefault(int(signals[a,i]),[]).append(i)
        return {'order':s,'next':{str(v):export(tuple(g),b-len(s)) for v,g in gs.items()}}
    root=tuple(range(K))
    path=here/f"policy-{len(requests)}-{info}-{k}.json"
    path.write_text(json.dumps(export(root,4),indent=2)+'\n')
    m,h,cost,s=plan(root,4)
    return s,[v/(K*scale) for v in (m,h,cost)]
for name,r in [('single',targets),('paired',pairs)]:
    for info in ('sparse','dense'):
        for k in (0,2):print(name,info,k,solve(info,k,r))
