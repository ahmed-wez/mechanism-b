"""Exact minimum signed integer magnitude for transplanted decision rules."""
from itertools import product, combinations
import json
from pathlib import Path
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

root=Path(__file__).resolve().parent
report=json.loads((root/'result.json').read_text())
def coords(matrix):
    a,b,c,d=np.array(matrix).T
    return np.column_stack([a+b+c+d,c-d,a+b-c-d,np.eye(len(a),dtype=int)[:,-1]])
new=coords(report['child_matrix'])
old=coords(report['parent_matrix'])
x=np.array([(*t,1) for t in product(range(-4,5),repeat=3)])
def witness(z,y):
    q=np.eye(4)
    rows=np.vstack([np.column_stack([(2*y[:,None]-1)*z,np.zeros(len(z))]),
                    np.column_stack([np.vstack([q,-q]),np.ones(8)])])
    ans=milp([0,0,0,0,1],integrality=np.ones(5),bounds=Bounds([-np.inf]*4+[0],np.inf),
             constraints=LinearConstraint(rows,np.r_[y.astype(int),np.zeros(8)],np.inf))
    assert ans.success
    w=np.rint(ans.x[:4]).astype(int)
    assert np.array_equal(z@w>0,y)
    return w

def refute_smaller(z,y,m):
    # For each integer direction the labels give an exact interval for the bias.
    # Extreme raw inputs suffice only if the desired class has actually occurred.
    pos=np.unique(z[y,:3],axis=0)
    neg=np.unique(z[~y,:3],axis=0)
    for first in range(-m,m+1):
        v=np.array([(first,b,c) for b,c in product(range(-m,m+1),repeat=2)]).T
        lower=np.maximum(-m,1-np.min(pos@v,axis=0))
        upper=np.minimum(m,-np.max(neg@v,axis=0))
        assert not np.any(lower<=upper)
out={}
for role in ('parent_h','parent_private'):
    raw=np.insert(old@report['models'][role]['head'],2,0)
    y=x@raw>0
    alternatives=[('learned',x@new),('raw',x)]
    patch=x@np.array(report['child_matrix'])
    for subset in combinations(range(4),3):
        cols=patch[:,subset]
        design=np.column_stack([cols,x[:,-1]])
        if np.linalg.matrix_rank(design)==4:
            alternatives.append(('pixels_'+''.join(map(str,subset)),design))
    for name,z in alternatives:
        w=witness(z,y)
        m=int(max(abs(w)))
        refute_smaller(z,y,m-1)
        out[role+'_'+name]=dict(limit=m,head=w.tolist(),positive=int(np.sum(y)),
                                checked=len(y))
(root/'boundary.json').write_text(json.dumps(out,indent=2)+'\n')
print(out)
