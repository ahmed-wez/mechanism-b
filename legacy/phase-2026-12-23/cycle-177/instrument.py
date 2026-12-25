"""Compile a two-party actuator from physical interventions. No wiring labels in learner input."""
import json
from itertools import permutations,product
from pathlib import Path
from functools import lru_cache
from fractions import Fraction
from collections import Counter,defaultdict

LAY=list(permutations(range(3)))
X=list(product(range(2),repeat=3))
ROUTES=list(product(range(4),repeat=3)) # source wire index 3 denotes a dead pulse
def rig(layout,routes,x,base,q):
    want=tuple(x[i] for i in layout)
    made=tuple(base^int(q>=0 and i==routes[q]) for i in layout)
    return want,made
def compile_archive(readings):
    hypotheses=[]
    for l in LAY:
        for r in ROUTES:
            if all(rig(l,r,X[x],0,q)==(tuple(y),tuple(m)) for x,q,y,m in readings):
                hypotheses.append((l,r))
    assert hypotheses
    return hypotheses
def acquire(l,r):
    reads=[];possible=[(a,b) for a in LAY for b in ROUTES]
    while len({b for _,b in possible})>1:
        def rank(exp):
            x,q=exp
            groups=Counter(rig(a,b,X[x],0,q) for a,b in possible)
            return sum(n*n for n in groups.values()),max(groups.values())
        x,q=min(product(range(8),range(3)),key=rank)
        y,m=rig(l,r,X[x],0,q)
        reads.append([x,q,y,m])
        possible=[(a,b) for a,b in possible if rig(a,b,X[x],0,q)==(y,m)]
    return reads,possible[0][1]
def recipe(r,x):
    major=int(sum(x)>=2)
    if len(set(x))==1:return major,-1
    minority=x.index(1-major)
    return major,r.index(minority) if minority in r else -1
def main():
    # Histories share a deterministic next experiment; simulate every lab.
    labs=[(a,b) for a in LAY for b in ROUTES];trees={};stats=Counter()
    def explore(states,reads):
        if len({b for _,b in states})==1:
            r=states[0][1]
            for l,s in states:
                assert s==r
                stats[len(reads)]+=1
                trees[str((l,s))]=dict(reads=reads,routes=s)
            return
        def groups(x,q):
            g=defaultdict(list)
            for a,b in states:g[rig(a,b,X[x],0,q)].append((a,b))
            return g
        options=[(sum(len(v)**2 for v in g.values()),max(map(len,g.values())),x,q,g)
                 for x,q in product(range(8),range(3)) for g in [groups(x,q)]]
        _,_,x,q,g=min(options,key=lambda o:o[:4])
        assert len(g)>1
        for (y,m),v in g.items():explore(v,reads+[[x,q,y,m]])
    explore(labs,[])
    classifications=Counter()
    for lab,row in trees.items():
        # Independently reconstruct scientific knowledge from just the sensor log.
        fitted=compile_archive(row['reads'])
        assert {m for _,m in fitted}=={tuple(row['routes'])}
        classifications[len(set(row['routes'])-{3})]+=1
    Path('calibration.json').write_text(json.dumps(trees,separators=(',',':')))
    print('panels:',stats,'reachable address counts:',classifications)
if __name__=='__main__':main()
