"""Allow mixed live wires and an offset repair. No extra specimen readings."""
from itertools import product, combinations
import json
import numpy as np
from pathlib import Path

root=Path(__file__).resolve().parent
r=json.loads((root/'result.json').read_text())
x=np.array([(*s,1) for s in product(range(-4,5),repeat=3)])
pm=np.array(r['parent_matrix'])
cm=np.array(r['child_matrix'])
def wires(y):
    return np.column_stack([y.sum(1),y[:,2]-y[:,3],y[:,0]+y[:,1]-y[:,2]-y[:,3]])
old=np.column_stack([wires(x[:,[0,1,3]]@pm),x[:,-1]])
patch=x@cm
bank=np.column_stack([x[:,:3],patch,wires(patch)])
v=np.array(list(product(range(-3,4),repeat=3))).T
out={}
for role in ('parent_h','parent_private'):
    desired=old@r['models'][role]['head']>0
    options=[]
    for cols in combinations(range(bank.shape[1]),3):
        # Identify the exactly admissible bias interval for every direction.
        pos=(bank[desired][:,cols]@v).min(axis=0)
        neg=(bank[~desired][:,cols]@v).max(axis=0)
        lo=np.maximum(-3,1-pos)
        hi=np.minimum(3,-neg)
        valid=np.flatnonzero(lo<=hi)
        if valid.size:
            k=int(valid[0])
            options.append(dict(cols=cols,w=[*v[:,k].tolist(),int(lo[k])]))
    if options:
        candidate=options[0]
        w=candidate['w']
        assert np.array_equal(bank[:,candidate['cols']]@w[:3]+w[3]>0,desired)
    routes=[set(option['cols']) for option in options]
    cut=next(failed for n in range(1,11) for failed in combinations(range(10),n)
             if all(route.intersection(failed) for route in routes))
    out[role]=dict(eligible_triples=len(options),first=options[:1],minimum_cut=cut,
                   single_faults_survived=sum(any(i not in route for route in routes) for i in range(10)))
# Common raw-origin shift; exact alternate witness independent of mixed routing.
for role,w in [('parent_h',[-1,3,0,-1]),('parent_private',[-3,1,0,1])]:
    shifted=x.copy()
    shifted[:,0]+=2
    shifted[:,1]-=2
    assert np.array_equal(shifted@w>0,old@r['models'][role]['head']>0)
(root/'routing.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
