"""Independent truth-table formula and adaptive/parallel fork lower bounds."""
from itertools import product,combinations
from pathlib import Path
from functools import lru_cache
import random,json
rng=random.Random(1)
layer=[rng.sample(range(5),3) for _ in range(7)]
out=[rng.sample(range(7),3) for _ in range(3)]
xs=list(product((0,1),repeat=5))
def trace(x):
    h=[int(sum(x[i] for i in g)>1) for g in layer]
    return tuple(int(sum(h[i] for i in g)>1) for g in out)
print('single flips at zero', [trace(x) for x in xs if sum(x)==1])
targets=[int(sum(x)>=3) for x in xs]
masks=list(product((-1,0,1),repeat=5))
splits=[]
for m in masks:
    keys=[trace([v if q==-1 else q for q,v in zip(m,x)]) for x in xs]
    splits.append(tuple(sum(1<<i for i,k in enumerate(keys) if k==v) for v in set(keys)))
yes=sum(1<<i for i,t in enumerate(targets) if t)
def pure(ids):return ids&yes in (0,ids)
@lru_cache(None)
def possible(ids,d):
    if pure(ids):return True
    if d==0:return False
    return any(all(possible(ids&v,d-1) for v in part) for part in splits)
full=(1<<32)-1
assert not possible(full,2) and possible(full,3)
free=splits[0]
for d in range(4):
    if all(possible(v,d) for v in free):
        print('worst EXTRA forks with free inherited outputs',d);break
checks=json.loads((Path(__file__).resolve().parent/'method.json').read_text())
for name,tree in checks.items():
    for x in xs:
        p=tree
        while 'pins' in p:
            k=trace([v if z==-1 else z for z,v in zip(p['pins'],x)])
            p=p['next'][''.join(map(str,k))]
        assert p['answer']==(int(sum(x)>=3) if name=='majority' else x[0])
