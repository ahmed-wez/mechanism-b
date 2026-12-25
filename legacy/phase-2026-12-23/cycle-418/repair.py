"""Diagnose inherited collisions, synthesize a bounded repair, test its scope."""
from pathlib import Path
from itertools import product,combinations
from collections import defaultdict
from functools import lru_cache
import json
import numpy as np

here=Path(__file__).resolve().parent
child=json.loads((here.parent/'cycle-417/successor.json').read_text())
old={tuple(x):tuple(map(int,k.split(','))) for k,x in child['decoder'].items()}
mix=np.array([[-2,-1,-1],[-1,-1,2]]).T
# Reconstruct the physical sensor frame used for the actual seed-zero serialized weights.
rng=np.random.default_rng(0)
rot=np.linalg.qr(rng.normal(size=(3,3)))[0]
rot[2]*=rng.choice([-1,1])
weights=np.array(child['encoder'])
def analog(x):
    return np.array(x)@rot@weights
def read(x,k,b):
    return int(np.clip(np.rint(analog(x)[k]+b),-1,1))
def code(x):
    return tuple(read(x,k,0) for k in (0,1))
assert all(code(x)==c for x,c in old.items())
xs=list(product((-1,0,1),repeat=3))
groups=defaultdict(list)
for i,x in enumerate(xs):groups[code(x)].append(i)
actions=list(product(range(2),range(-4,5)))
cols=[[read(x,*a) for x in xs] for a in actions]
def build(labels):
    @lru_cache(None)
    def plan(ids):
        if len({labels[i] for i in ids})==1:return 0,0,{'out':labels[ids[0]]}
        best=None
        for a,col in enumerate(cols):
            gs={v:tuple(i for i in ids if col[i]==v) for v in (-1,0,1)}
            gs={v:g for v,g in gs.items() if g}
            if len(gs)==1:continue
            kids={v:plan(g) for v,g in gs.items()}
            if any(sol is None for sol in kids.values()):continue
            cost=len(ids)+sum(c for c,_,_ in kids.values())
            depth=1+max(d for _,d,_ in kids.values())
            if best is None or (cost,depth)<best[:2]:
                best=cost,depth,{'probe':actions[a],'next':{str(v):s[2] for v,s in kids.items()}}
        return best
    sols={str(c):plan(tuple(g)) for c,g in groups.items()}
    return sum(s[0] for s in sols.values()),max(s[1] for s in sols.values()),{c:s[2] for c,s in sols.items()}
tasks={'state':xs,'human':[int(v>0) for u,v,p in xs],'production':[int(p>0) for u,v,p in xs]}
trees={}
for name,labels in tasks.items():
    total,depth,trees[name]=build(labels)
    print(name,'extra reads / 27',total,'maximum',depth)
out=here/'child.json'
out.write_text(json.dumps(trees,indent=2)+'\n')
trees=json.loads(out.read_text())
for name,tree in trees.items():
    for i,x in enumerate(xs):
        node=tree[str(code(x))]
        while 'probe' in node:node=node['next'][str(read(x,*node['probe']))]
        assert np.array_equal(node['out'],tasks[name][i])
pairs=[(xs[i],xs[j]) for g in groups.values() for i,j in combinations(g,2)
       if tasks['human'][i]!=tasks['human'][j]]
print('conflicting pairs',len(pairs),'example',pairs[0])
# Held-out test on broader support. Find a conflict surviving EVEN continuous raw projections.
wide=list(product(range(-3,4),repeat=3))
fibers=defaultdict(list)
for x in wide:fibers[tuple(x@mix)].append(x)
a,b=next((a,b) for g in fibers.values() for a,b in combinations(g,2) if (a[1]>0)!=(b[1]>0))
print('exact analog alias under intended integer map',a,b,tuple(a@mix))
assert all(read(a,*act)==read(b,*act) for act in actions)
print('wide ideal conflicts',sum(len({x[1]>0 for x in g})>1 for g in fibers.values()))
err=max(max(abs(analog(x)-x@mix)) for x in wide)
assert err<0.5
print('maximum register deviation on 343 fixtures',float(err))
# Select a scalar comparison measurement that resolves every scientifically demonstrated
# sign conflict inside analog fibers. No rule about which channel to select is supplied.
conflicts=[(a,b) for g in fibers.values() for a,b in combinations(g,2) if (a[1]>0)!=(b[1]>0)]
separators=[(k,level) for k,level in product(range(3),range(-3,4))
            if all((a[k]>level)!=(b[k]>level) for a,b in conflicts)]
print('separating comparator settings',separators)
heldout=[x for x in wide if x not in xs]
# Select comparator by agreement with bounded commissioning decisions only.
choices=[(k,level) for k,level in product(range(3),range(-3,4))
         if all((x[k]>level)==bool(t) for x,t in zip(xs,tasks['human']))]
assert choices==[(1,0)]
k,level=choices[0]
assert all((x[k]>level)==(x[1]>0) for x in heldout)
print('new direction transfer',len(heldout))
