"""Exact physical replay using integer weights for each independent panel in a regime."""
from fractions import Fraction as F
import json,sys
from pathlib import Path
from functools import lru_cache
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'cycle-425'))
from frontier import raw_laws
data=json.loads((here/'controllers.json').read_text())
for n,w in enumerate(raw_laws):
    wt=[int(v)+int(a) for v,a in zip(w,reversed(w))]
    total=sum(wt)
    for s in range(8):assert sum(v for x,v in enumerate(wt) if x>>s&1)*2==total
    @lru_cache(None)
    def values(t,index):
        i,a,b=data['programs'][str(t)][index]
        correct=adverse=0
        for x,v in enumerate(wt):
            act=(a,b)[x>>i&1]
            correct+=v*(act==(x>>t&1));adverse+=v*(act==1 and not x>>t&1)
        return F(correct,total),F(adverse,total)
    def replay(tree):
        if 'ids' in tree:
            obs=[values(i,j) for i,j in enumerate(tree['ids'])]
            return tuple(sum(v)/8 for v in zip(*obs))
        a,b=data['pairs'][tree['pair']]
        prob=F(sum(v for x,v in enumerate(wt) if (x>>a&1)==(x>>b&1)),total)
        return tuple((1-prob)*l+prob*r for l,r in zip(*[replay(t) for t in tree['children']]))
    for depth in range(3):
        p,h=[replay(data['trees'][str((k,depth))]) for k in (1,2)]
        assert p==h
        print(n,depth,*map(str,p))
