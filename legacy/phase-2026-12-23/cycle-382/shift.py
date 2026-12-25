"""Independent scalar audit of support equivalence and diagnostic challenge design."""
from itertools import combinations_with_replacement,permutations
from pathlib import Path
import json
from collections import defaultdict
source=json.loads(Path(__file__).with_name('results.json').read_text())
worlds=source['worlds']
assign=list(permutations((1,3,5,7)))
actions=list(combinations_with_replacement(range(5),2))
def outcome(w,r,a):
    damage=any(w>>r[i-1]&1 for i in a if i)
    viable=(not damage)*sum(w>>(2*i-2)&1 for i in a if i)
    return viable,damage
groups=defaultdict(list)
for r in assign:
    sig=tuple(outcome(w,r,a)[0] for w in worlds for a in actions)
    groups[sig].append(r)
out=[]
for p,q in groups.values():
    assert all(outcome(w,p,a)==outcome(w,q,a) for w in worlds for a in actions)
    witness=None;conflict=None
    for w in range(256):
        pv=[outcome(w,p,a) for a in actions];qv=[outcome(w,q,a) for a in actions]
        if witness is None:
            for a,x,y in zip(actions,pv,qv):
                if x[0]!=y[0]:
                    witness=(w,a,x,y);break
        def best(v):
            m=max(b for b,h in v if not h)
            return {a for a,(b,h) in zip(actions,v) if not h and b==m}
        if conflict is None and not (best(pv)&best(qv)):conflict=w
    assert witness and conflict is not None
    out.append(dict(alternatives=[p,q],diagnostic=witness,unavoidable_decision_conflict=conflict))
print(json.dumps(out,indent=1))
