"""Refit the protective scientist after granting both architectures a third reading."""
from functools import lru_cache
from monitor import s,weights,Y,P,rule,metric
from depth import space,solve
import json
@lru_cache(None)
def fit(rows,avail,k):
    totals=(weights[0,list(rows),None]*s[list(rows)]*Y).sum(axis=0)
    a=int(totals.argmax());best=int(totals[a]),{'offer':a}
    if k:
        for j in avail:
            groups=[tuple(w for w in rows if s[w,j]==b) for b in (0,1)]
            if not all(groups):continue
            kids=[fit(g,tuple(a for a in avail if a!=j),k-1) for g in groups]
            v=sum(c[0] for c in kids)
            if v>best[0]:best=v,{'q':j,'next':[c[1] for c in kids]}
    return best
_,new=fit(tuple(i for i,v in enumerate(weights[0]) if v),tuple(range(8)),3)
(P/'successor.json').write_text(json.dumps(new,indent=2)+'\n')
ref=json.loads((P/'successor.json').read_text())
out={'performance':[metric(t) for m,t in space(3,ref)[2]],
     'joint_oracle_premium':{d:solve(d,True,reference=ref)['gain'] for d in (3,4)}}
(P/'new_reference.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
