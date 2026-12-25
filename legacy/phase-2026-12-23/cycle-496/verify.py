"""Replay inherited controllers on every input and independently count feasible wirings."""
from itertools import combinations,product
from pathlib import Path
import json
import numpy as np
from pilot import sensors,good,test

root=Path(__file__).resolve().parent
r=json.loads((root/'result.json').read_text())
layout=json.loads((root/'routing.json').read_text())
weights=np.array(list(product(range(-3,4),repeat=4)))
def signals(inputs,matrix):
    p=inputs@np.array(matrix)
    return p,np.column_stack([p.sum(1),p[:,2]-p[:,3],p[:,:2].sum(1)-p[:,2:].sum(1)])
def banks(inputs):
    one=np.ones(len(inputs),int)
    _,old=signals(np.column_stack([inputs[:,:2],one]),r['parent_matrix'])
    pixels,new=signals(np.column_stack([inputs,one]),r['child_matrix'])
    return np.column_stack([old,one]),np.column_stack([inputs,pixels,new])
x=np.array(list(product(range(-4,5),repeat=3)))
old,bank=banks(x)
_,live=banks(sensors[test][:,r['cols']])
child={}
for role in layout:
    labels=old@r['models'][role]['head']>0
    probe=np.r_[np.flatnonzero(labels)[::5],np.flatnonzero(~labels)[::19]]
    found=[]
    for cols in combinations(range(10),3):
        def design(a):
            return np.column_stack([a[:,cols],np.ones(len(a),int)])
        matches=np.all((design(bank[probe])@weights.T>0)==labels[probe,None],axis=0)
        if matches.any() and np.any(np.all((design(bank)@weights[matches].T>0)==labels[:,None],axis=0)):
            found.append(set(cols))
    assert len(found)==layout[role]['eligible_triples']
    route=layout[role]['first'][0]
    decisions=live[:,route['cols']]@route['w'][:3]+route['w'][3]>0
    assert (int(sum(decisions & good[test])),int(sum(decisions & ~good[test])))==(
        r['models'][role]['tp'],r['models'][role]['fp'])
    child[role]=route
child.update(sensor_indices=r['cols'],science_matrix=r['child_matrix'],scale=r['child_scale'],offset=8)
(root/'child.json').write_text(json.dumps(child,indent=2)+'\n')
print('Independent routing enumeration, inherited actions and held-out consequence counts verified.')
