"""Adaptive scientific calibration from receipts that omit the sign of the total."""
import itertools,json
from functools import lru_cache
from pathlib import Path
import numpy as np
p=Path(__file__).parent
h=tuple(json.loads((p/'results.json').read_text())['h'])
def bins(n,k):
    if k==1:yield (n,);return
    for j in range(n+1):
        for rest in bins(n-j,k-1):yield (j,)+rest
design=np.array(list(bins(10,6)))
world=np.array([w for w in itertools.permutations(range(1,7)) if w[0]<=3])
read=np.abs(design@world.T-35)
first=next(i for i,c in enumerate(design) if tuple(c)==h)
def split(ids,i):
    vals=read[i,list(ids)]
    return {int(v):tuple(np.array(ids)[vals==v]) for v in np.unique(vals)}
movement=np.maximum(design-np.array(h),0).sum(1)
def select(ids):
    # Minimize the worst unresolved cell, then expected remaining candidates;
    # finally minimize departures from an h-batch when multiple probes tie.
    counts=np.stack([(read[:,ids]==v).sum(1) for v in range(26)],axis=1)
    return int(np.lexsort((np.arange(len(design)),movement,(counts**2).sum(1),counts.max(1)))[0])
def grow(ids,root=False):
    if len(ids)==1:return {'class':int(ids[0])}
    i=first if root else select(ids)
    parts=split(ids,i)
    assert len(parts)>1
    return {'c':design[i].tolist(),'next':{k:grow(v) for k,v in parts.items()}}
tree=grow(tuple(range(360)),True)
# Serialize the fitted procedure; a fresh consumer sees only an aggregate reading.
tree=json.loads(json.dumps(tree))
depths=[];edits=[];leaves=[]
for w in itertools.permutations(range(1,7)):
    node=tree;depth=0;changes=0
    while 'c' in node:
        c=node['c']
        value=abs(sum(x*y for x,y in zip(c,w))-35)
        node=node['next'][str(value)]
        depth+=1;changes+=sum(max(0,j-k) for j,k in zip(c,h))
    representative=world[node['class']]
    assert np.array_equal(representative,w) or np.array_equal(7-representative,w)
    depths.append(depth);edits.append(changes);leaves.append(node['class'])
counts=np.bincount(leaves)
assert np.all(counts==2)
first_cell=max(map(len,split(tuple(range(360)),first).values()))
out=dict(tree=tree,depth_hist={str(d):depths.count(d) for d in set(depths)},
    worst_first_cell=first_cell,mean_depth=float(np.mean(depths)),mean_changes=float(np.mean(edits)),classes=len(counts))
(p/'science.json').write_text(json.dumps(out,indent=2)+'\n')
print({k:v for k,v in out.items() if k!='tree'})
