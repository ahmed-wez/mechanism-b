"""Test a fresh mandate on inherited science and exhaustive feasible command outputs."""
import json
from pathlib import Path
from itertools import product
import numpy as np
from deployment import histories,LAYOUT,X

tree=json.loads((Path(__file__).resolve().parents[1]/'cycle-175/anticipatory-tree.json').read_text())
results={}
for orientation in ('beneficiary','private'):
    scores=np.zeros((3,2),int);total=0
    for j,h,w in histories(tree,orientation,np.ones(6,dtype=int)):
        for x in X:
            wanted=np.array(x)[LAYOUT]
            # Full dictionary can realize every binary three-vector by one fill and at most one pulse.
            options=[]
            for m in X:
                realized=np.array(m)[LAYOUT]
                options.append((int(w@(realized[:,j]==wanted[:,j])),int(w@(realized[:,h]!=wanted[:,h]))))
            a=np.array(options)
            scores[0]+=a[X.index(x)]
            scores[1]+=a[np.argmax(100000*a[:,1]+a[:,0])]
            scores[2]+=a[np.argmax(100000*a[:,0]+a[:,1])]
            total+=sum(w)
    results[orientation]=(scores/total).tolist()
Path('correction.json').write_text(json.dumps(results,indent=2));print(results)
