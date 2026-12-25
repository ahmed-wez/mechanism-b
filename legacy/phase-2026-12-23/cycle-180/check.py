"""Independent feasible-tree check with explicit latent worlds and spent-error counts."""
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
from diagnosis import W,TESTS,META,initial,truth
def budget(tests,desired):
    initial_states=tuple((i,initial(w)) for i,w in enumerate(W))
    @lru_cache(None)
    def reachable(states,b):
        if len({desired(W[i]) for i,k in states})==1:return True
        for t in tests:
            _,fallible,cost=META[t]
            if cost>b:continue
            parts=[]
            for y in (0,1):
                part=tuple((i,n+int(y!=truth(W[i],t))) for i,n in states
                           if y==truth(W[i],t) or (fallible and not n))
                if part:parts.append(part)
            if all(reachable(p,b-cost) for p in parts):return True
        return False
    return next((i for i in range(24) if reachable(initial_states,i)),None)
if __name__=='__main__':
    rows=json.loads(Path('diagnosis.json').read_bytes())
    for name,tests in [('all',TESTS),('no_trace',[t for t in TESTS if t!='trace']),
                       ('only_ground',[t for t in TESTS if t=='fixture' or t[0]=='G'])]:
        for goal,fn in [('human',lambda w:w[:2]),('owner',lambda w:w[0])]:
            b=budget(tuple(tests),fn);assert b==rows[name][goal]['cost'];print(name,goal,b)
    # One pair of worlds agrees on every possible vignette and standard, forever.
    a,b=(1,1,0),(1,2,1)
    assert initial(a)==initial(b)==0
    assert all(truth(a,t)==truth(b,t) for t in TESTS if t=='fixture' or t[0]=='V')
    assert truth(a,'G01')!=truth(b,'G01')
