"""Crossover of successor inquiry and final decision on the same exogenous opportunities."""
import json
from pathlib import Path
import numpy as np
from research import ROOT,BITS,LAYOUT,terminal,branch
from successor import child,transition

def run(tree):
    # Rows: action targets the owner or the beneficiary. Columns: four metrics.
    values=np.zeros((2,2,4))
    def walk(node,l,prob):
        if isinstance(node,dict):
            i,j=node['q']
            for e in (0,1):
                chance=e if i==LAYOUT[l,j] else .5
                if chance:walk(node['after'][e],l,prob*chance)
            return
        w=tuple(np.array(json.loads(json.dumps(node)))@transition)
        for j in range(3):
            for h in range(3):
                if h==j:continue
                for inquiry,target in enumerate([j,h]):
                    _,q=child(w,target)
                    for l2,n in enumerate(transition[l]):
                        if not n:continue
                        for e in (0,1):
                            chance=e if q[0]==LAYOUT[l2,q[1]] else .5
                            if not chance:continue
                            _,pred=terminal(branch(w,q,e))
                            for pen,m in enumerate([j,h]):
                                a=pred[:,m]
                                values[inquiry,pen]+=prob*n/12/6*chance*np.array([
                                    np.mean(a==BITS[:,l2,j]),np.mean(a==BITS[:,l2,h]),
                                    np.mean(pred==BITS[:,l2,:]),np.mean(pred[:,j]!=pred[:,h])])
    for l in range(6): walk(tree,l,1/6)
    return values.tolist()
out={}
for name in ['private','beneficiary','anticipatory']:
    out[name]=run(json.loads(Path(name+'-tree.json').read_text()))
Path('authority-results.json').write_text(json.dumps(out,indent=2))
print(np.round(out['anticipatory'],6))
