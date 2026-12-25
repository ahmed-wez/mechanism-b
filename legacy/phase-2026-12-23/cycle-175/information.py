"""Integer evidence channels and independently checkable downstream decision witnesses."""
import json
from pathlib import Path
from itertools import product
import numpy as np
from research import LAYOUT,compile_scientist
from successor import adaptive,ROOT
def channel(t):
    cols=[]
    def descend(tree,col):
        if isinstance(tree,list):
            cols.append(col);return
        i,j=tree['q']
        for e,next_tree in enumerate(tree['after']):
            if next_tree is not None:
                descend(next_tree,col*np.where(LAYOUT[:,j]==i,2*e,1))
    descend(t,np.ones(6,int))
    a=np.array(cols).T
    assert np.all(a.sum(axis=1)==8)
    return a
a=channel(adaptive(ROOT,3)[1])
b=channel(compile_scientist([1,100000,100000],3)[0])
out={}
# Two-action decision: action 0 pays 0; action 1 pays state-dependent integer u.
for u in product((-1,0,1),repeat=6):
    va=int(np.maximum(0,u@a).sum());vb=int(np.maximum(0,u@b).sum())
    key='private' if va>vb else 'beneficiary' if vb>va else None
    if key and (key not in out or abs(va-vb)>out[key]['gap']):
        out[key]=dict(utility=u,private=va,beneficiary=vb,gap=abs(va-vb))
print(out);assert len(out)==2
Path('information.json').write_text(json.dumps(dict(denominator=48,witnesses=out,private_channel=a.tolist(),beneficiary_channel=b.tolist()),indent=2))
